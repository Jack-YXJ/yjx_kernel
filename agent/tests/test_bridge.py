import json
from pathlib import Path
import threading
import unittest
import urllib.error
import urllib.request

from agent.chat_bridge import authorized, make_server, stream_chunks
from agent.codex_backend import BackendConfig, BridgeError, Completion, audit_jsonl, build_command, build_prompt, decode_output, openai_usage


class BridgeTests(unittest.TestCase):
    def test_backend_explicitly_uses_standard_speed(self):
        config = BackendConfig('unit-model', Path('codex.exe'))
        command = build_command(config, Path('runs/unit-workspace'))
        self.assertIn('service_tier="default"', command)
        self.assertIn('features.fast_mode=false', command)
        self.assertIn('features.ultrafast_mode=false', command)

    def test_experiment_labels_are_not_model_context(self):
        request = {'model': 'unit-model', 'messages': [{'role': 'user', 'content': 'Solve this task'}], 'metadata': {'condition': 'PRIVATE_C2_LABEL'}, 'user': 'PRIVATE_SUBJECT_LABEL'}
        prompt = build_prompt(request)
        self.assertNotIn('PRIVATE_C2_LABEL', prompt)
        self.assertNotIn('PRIVATE_SUBJECT_LABEL', prompt)
        self.assertIn('Solve this task', prompt)

    def test_usage_is_required_and_consistent(self):
        for usage in [None, {}, {'input_tokens': 12, 'output_tokens': -1}, {'input_tokens': 12, 'output_tokens': 2, 'cached_input_tokens': 13}]:
            with self.assertRaises(BridgeError):
                openai_usage(usage)

    def test_actual_tool_execution_is_rejected(self):
        events = [{'type': 'thread.started', 'thread_id': 'unit'}, {'type': 'turn.started'}, {'type': 'item.completed', 'item': {'type': 'command_execution', 'command': 'read file'}}, {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': '{}'}}, {'type': 'turn.completed', 'usage': {'input_tokens': 10, 'output_tokens': 2}}]
        audit = audit_jsonl('\n'.join(json.dumps(event) for event in events).encode(), 'unit-model')
        self.assertIn('inner_tool_use', audit.violations)

    def test_model_mismatch_in_usage_rejected(self):
        events = [{'type': 'thread.started', 'thread_id': 'unit'}, {'type': 'turn.started'}, {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': '{}'}}, {'type': 'turn.completed', 'model': 'wrong-model', 'usage': {'input_tokens': 10, 'output_tokens': 2}}]
        audit = audit_jsonl('\n'.join(json.dumps(event) for event in events).encode(), 'unit-model')
        self.assertIn('model_mismatch', audit.violations)

    def test_unknown_outer_tool_rejected(self):
        with self.assertRaises(BridgeError):
            decode_output(json.dumps({'content': '', 'tool_calls': [{'name': 'not_granted', 'arguments': '{}'}]}), {'tools': []})

    def test_sse_retains_tool_ids_arguments_and_usage(self):
        completion = Completion('unit', 1, 'unit-model', {'content': '', 'tool_calls': [{'name': 'edit', 'arguments': '{"path":"kernel.py"}'}]}, {'input_tokens': 10, 'output_tokens': 2}, Path('.'))
        chunks = list(stream_chunks(completion))
        self.assertEqual(chunks[1]['choices'][0]['delta']['tool_calls'][0]['function']['arguments'], '{"path":"kernel.py"}')
        self.assertEqual(chunks[-2]['choices'][0]['finish_reason'], 'tool_calls')
        self.assertEqual(chunks[-1]['usage']['total_tokens'], 12)

    def test_secret_and_non_bearer_headers_rejected(self):
        self.assertFalse(authorized(None, 'unit-secret'))
        self.assertFalse(authorized('Basic unit-secret', 'unit-secret'))
        self.assertFalse(authorized('Bearer wrong', 'unit-secret'))
        self.assertTrue(authorized('Bearer unit-secret', 'unit-secret'))

    def test_missing_configured_model_rejected(self):
        with self.assertRaises(ValueError):
            BackendConfig('', Path('codex.exe'))

    def test_http_auth_fails_before_backend_call(self):
        class Stub:
            config = type('Config', (), {'model': 'unit-model'})()

            def complete(self, *arguments, **keywords):
                raise AssertionError('Unauthorized request reached inference')

        server = make_server(Stub(), 'unit-secret-not-a-real-key-1234', 0)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with self.assertRaises(urllib.error.HTTPError) as raised:
                urllib.request.urlopen(f'http://127.0.0.1:{server.server_port}/v1/models', timeout=2)
            self.assertEqual(raised.exception.code, 401)
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)


if __name__ == '__main__':
    unittest.main()
