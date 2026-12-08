from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import time

from .codex_backend import BackendConfig, BridgeError, CodexBackend, probe_cli, strict_json, validate_request


MAX_BODY_BYTES = 8 * 1024 * 1024


def stream_chunks(completion):
    response = completion.response()
    common = {key: response[key] for key in ('id', 'created', 'model')}
    common['object'] = 'chat.completion.chunk'
    message = response['choices'][0]['message']
    yield {**common, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]}
    if message.get('content'):
        yield {**common, 'choices': [{'index': 0, 'delta': {'content': message['content']}, 'finish_reason': None}]}
    for index, call in enumerate(message.get('tool_calls', [])):
        yield {**common, 'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': index, **call}]}, 'finish_reason': None}]}
    yield {**common, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': response['choices'][0]['finish_reason']}]}
    yield {**common, 'choices': [], 'usage': response['usage']}


def authorized(header, secret):
    if not isinstance(header, str) or not header.startswith('Bearer '):
        return False
    return hmac.compare_digest(header[7:].encode('utf-8'), secret.encode('utf-8'))


def make_server(backend, secret, port):
    if not secret or len(secret) < 24:
        raise ValueError('YJX_BRIDGE_KEY must contain at least 24 characters')
    active = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, format_string, *arguments):
            return None

        def setup(self):
            super().setup()
            self.connection.settimeout(1200)

        def send_json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Connection', 'close')
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def check_auth(self):
            if not authorized(self.headers.get('Authorization'), secret):
                self.send_json(401, {'error': {'message': 'Unauthorized', 'type': 'authentication_error'}})
                return False
            return True

        def do_GET(self):
            if not self.check_auth():
                return
            if self.path == '/v1/models':
                self.send_json(200, {'object': 'list', 'data': [{'id': backend.config.model, 'object': 'model', 'owned_by': 'yjx-local-codex-bridge'}]})
            elif self.path == '/health':
                self.send_json(200, {'status': 'ready', 'model': backend.config.model, 'busy': active.locked()})
            else:
                self.send_json(404, {'error': {'message': 'Unknown endpoint'}})

        def do_POST(self):
            if not self.check_auth():
                return
            if self.path != '/v1/chat/completions':
                self.send_json(404, {'error': {'message': 'Unknown endpoint'}})
                return
            try:
                if self.headers.get('Transfer-Encoding'):
                    raise BridgeError('unsupported_transfer_encoding', 'Use a Content-Length body.', 400)
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= MAX_BODY_BYTES:
                    raise BridgeError('invalid_body_size', 'Request body is empty or too large.', 413)
                wire = self.rfile.read(length)
                if len(wire) != length:
                    raise BridgeError('incomplete_body', 'Request body is incomplete.', 400)
                request = validate_request(strict_json(wire), backend.config.model)
            except BridgeError as error:
                self.send_json(error.status, error.as_dict())
                return
            except (ValueError, UnicodeDecodeError, TimeoutError, OSError):
                self.send_json(400, {'error': {'message': 'Invalid request body', 'type': 'invalid_request_error'}})
                return
            queue_timeout = 900.0
            wait_start = time.monotonic()
            if not active.acquire(timeout=queue_timeout):
                self.send_json(429, BridgeError('busy', f'Model bridge queue wait timed out ({queue_timeout:.0f}s); only one model request can run at a time.', 429).as_dict())
                return
            queue_wait_seconds = time.monotonic() - wait_start
            if queue_wait_seconds > 1.0:
                print(f'[chat_bridge] request waited in queue for {queue_wait_seconds:.1f}s before acquiring model slot', file=sys.stderr, flush=True)
            try:
                if not request.get('stream', False):
                    self.send_json(200, backend.complete(request, wire_sha256=hashlib.sha256(wire).hexdigest()).response())
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Connection', 'close')
                self.end_headers()
                connected = True
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(backend.complete, request, wire_sha256=hashlib.sha256(wire).hexdigest())
                    while not future.done():
                        try:
                            future.result(timeout=10)
                        except concurrent.futures.TimeoutError:
                            if connected:
                                try:
                                    self.wfile.write(b': yjx waiting for fixed model\n\n')
                                    self.wfile.flush()
                                except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                                    connected = False
                        except BridgeError:
                            break
                    try:
                        completion = future.result()
                        packets = stream_chunks(completion)
                    except BridgeError as error:
                        packets = [error.as_dict()]
                    if connected:
                        try:
                            for packet in packets:
                                self.wfile.write(('data: ' + json.dumps(packet, ensure_ascii=False) + '\n\n').encode('utf-8'))
                            self.wfile.write(b'data: [DONE]\n\n')
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                            connected = False
                self.close_connection = True
            except BridgeError as error:
                self.send_json(error.status, error.as_dict())
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                self.close_connection = True
            finally:
                active.release()

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.daemon_threads = False
    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--codex-bin', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18723)
    arguments = parser.parse_args()
    secret = os.environ.get('YJX_BRIDGE_KEY')
    if not secret:
        raise SystemExit('YJX_BRIDGE_KEY environment variable is required')
    config = BackendConfig(model=arguments.model, codex_bin=arguments.codex_bin)
    backend = CodexBackend(config, cli_version=probe_cli(config))
    server = make_server(backend, secret, arguments.port)
    print(json.dumps({'event': 'bridge_ready', 'pid': os.getpid(), 'model': config.model, 'host': '127.0.0.1', 'port': server.server_port}), flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
