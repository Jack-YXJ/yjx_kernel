"""Trusted per-task admission/usage proxy. No model invocation on import.

The CLI bridge has advisory output limits, so a request can cross the pilot
boundary. Record overshoot and block immediately; never describe this as a hard
provider-side token cap. Unknown usage blocks all subsequent requests.
"""
from __future__ import annotations

import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import threading
import time
import urllib.error
import urllib.request
import uuid

from .common import MODEL, read_json, write_json


class AccountingError(RuntimeError):
    pass


def receipt_from_wire(body, content_type):
    if "text/event-stream" in content_type:
        packets, done = [], False
        for line in body.decode("utf-8").splitlines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
            else:
                packets.append(json.loads(data))
        if not done:
            raise AccountingError("incomplete_sse")
    else:
        packets = [json.loads(body)]
    if any("error" in p for p in packets):
        raise AccountingError("bridge_error_usage_unresolved")
    receipts = [p for p in packets if p.get("usage") is not None]
    if len(receipts) != 1 or receipts[0].get("model") != MODEL:
        raise AccountingError("missing_duplicate_or_wrong_model_usage")
    packet, usage = receipts[0], receipts[0]["usage"]
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if type(usage.get(key)) is not int or usage[key] < 0:
            raise AccountingError("invalid_usage")
    if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
        raise AccountingError("inconsistent_usage")
    if not isinstance(packet.get("id"), str) or not packet["id"]:
        raise AccountingError("missing_bridge_request_id")
    return {"bridge_request_id": packet["id"], "usage": usage, "model": MODEL}


class Ledger:
    def __init__(self, path, limit=512000):
        self.path, self.limit = path, limit
        self.lock = threading.RLock()
        if not path.exists():
            write_json(path, {"limit": limit, "total": 0, "receipts": [], "inflight": None,
                              "unknown": False, "overshoot": 0, "retry_pending": False,
                              "retry_exhausted": False, "usage_retries": 0,
                              "budget_semantics": "stop_at_confirmed_request_boundary",
                              "cost_basis": "codex_subscription_jsonl_tokens", "api_usd": None})
        if self.read()["limit"] != limit:
            raise AccountingError("budget_configuration_changed")
        self.check()

    def read(self):
        return read_json(self.path)

    def check(self):
        value = self.read()
        if value["inflight"] or value["unknown"]:
            raise AccountingError("usage_unresolved_no_retry")
        if value["total"] >= value["limit"]:
            raise AccountingError("budget_exhausted")
        return value

    def begin(self, body):
        with self.lock:
            value = self.check()
            row = {"id": uuid.uuid4().hex, "started_at": time.time(), "model": MODEL,
                   "request_sha256": hashlib.sha256(body).hexdigest()}
            value["inflight"] = row
            write_json(self.path, value)
            return row["id"]

    def finish(self, identifier, receipt=None, failure=None):
        with self.lock:
            value = self.read()
            if not value["inflight"] or value["inflight"]["id"] != identifier:
                raise AccountingError("receipt_identity_mismatch")
            row = {**value["inflight"], "finished_at": time.time(), "failure": failure}
            if receipt is not None:
                if any(r.get("bridge_request_id") == receipt["bridge_request_id"] for r in value["receipts"]):
                    receipt, failure = None, "duplicate_bridge_receipt"
                else:
                    row.update(receipt)
                    value["total"] += receipt["usage"]["total_tokens"]
            if receipt is None:
                value["unknown"] = True
                row.update(usage=None, failure=failure)
            value["receipts"].append(row)
            value["inflight"] = None
            value["overshoot"] = max(0, value["total"] - value["limit"])
            write_json(self.path, value)
            return value


class BudgetProxy:
    def __init__(self, ledger, bridge_key, upstream="http://127.0.0.1:18723/v1"):
        if upstream != "http://127.0.0.1:18723/v1" or len(bridge_key) < 24:
            raise ValueError("Fixed localhost bridge and env-only credential required")
        self.ledger, self.key, self.token = ledger, bridge_key, secrets.token_urlsafe(32)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return None

            def send(self, status, payload, content_type="application/json"):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                identifier, settled = None, False
                try:
                    if self.path != "/v1/chat/completions" or not hmac.compare_digest(
                            self.headers.get("Authorization", ""), "Bearer " + owner.token):
                        self.send(401, b'{"error":{"message":"unauthorized"}}')
                        return
                    if self.headers.get("Transfer-Encoding"):
                        raise AccountingError("unsupported_transfer_encoding")
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 8 * 1024 * 1024:
                        raise AccountingError("invalid_request_size")
                    self.connection.settimeout(1000)
                    body = self.rfile.read(size)
                    payload = json.loads(body)
                    if (len(body) != size or payload.get("model") != MODEL
                            or payload.get("reasoning_effort", "high") != "high"):
                        raise AccountingError("fixed_model_policy_violation")
                    # Reject, do not silently rewrite model/sampling controls.
                    if payload.get("temperature") is not None or payload.get("top_p") is not None:
                        raise AccountingError("unsupported_sampling_control")
                    identifier = owner.ledger.begin(body)
                    request = urllib.request.Request(upstream + "/chat/completions", data=body,
                        headers={"Authorization": "Bearer " + owner.key, "Content-Type": "application/json"})
                    # Do not inherit an external HTTP proxy for the loopback tunnel.
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    with opener.open(request, timeout=1000) as response:
                        wire = response.read(32 * 1024 * 1024 + 1)
                        content_type = response.headers.get("Content-Type", "")
                    if len(wire) > 32 * 1024 * 1024:
                        raise AccountingError("response_too_large")
                    receipt = receipt_from_wire(wire, content_type)
                    state = owner.ledger.finish(identifier, receipt)
                    settled = True
                    if state["unknown"] or state["overshoot"]:
                        raise AccountingError("usage_boundary_exceeded_or_unresolved")
                    # Publish tool calls only AFTER the authoritative usage receipt is durable.
                    self.send(200, wire, content_type)
                except Exception as error:
                    if identifier and not settled:
                        owner.ledger.finish(identifier, failure=type(error).__name__)
                    # No upstream headers, bodies, prompt text or credentials in diagnostics.
                    message = str(error) if isinstance(error, AccountingError) else type(error).__name__
                    try:
                        self.send(503, json.dumps({"error": {"message": message, "retryable": False}}).encode())
                    except (BrokenPipeError, ConnectionResetError, TimeoutError):
                        return  # The durable receipt/unknown marker already exists.

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = False
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
