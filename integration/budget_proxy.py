"""Trusted per-task admission/usage proxy. No model invocation on import.

The CLI bridge has advisory output limits, so a request can cross the pilot
boundary. Record overshoot and block immediately; never describe this as a hard
provider-side token cap.

A dispatch whose response never arrives cannot report usage. Treating that as
permanently unresolved poisons the whole campaign on one transient upstream
stall: the ledger refuses every later request, so a 12-episode run dies at
episode 3. Instead the prompt side is charged (the provider demonstrably read
it), the completion side is recorded as unresolved, and a bounded number of
such events is tolerated. Exceeding that bound still stops the run, so silent
unbounded loss can never accumulate.
"""
from __future__ import annotations

import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.request
import uuid

from .common import MODEL, read_json, write_json


class AccountingError(RuntimeError):
    pass


# Transient transport failures are survivable; systematic ones are not.
MAX_UNRESOLVED_USAGE = int(os.environ.get("YJX_MAX_UNRESOLVED_USAGE", "4"))


def unresolved_exhausted(value):
    """True only once lost completions stop being a transient nuisance.

    A single lost response must not void a twelve-episode campaign, but silent
    unbounded loss must never accumulate either, so the bound is explicit.
    """
    return int(value.get("unresolved_count", 0)) >= MAX_UNRESOLVED_USAGE


def upstream_body(provider, model, body):
    """Keep Codex requests unchanged. Convert Direct's fixed request for DeepSeek."""
    if provider != "deepseek":
        return body
    payload = json.loads(body)
    # deepseek-flash spends most of its budget on reasoning tokens: a single
    # source-emitting turn was observed at 23k-28k completion tokens, and 32768
    # still truncated. Probed directly against the live endpoint, 65536 is
    # accepted and returns finish_reason=stop, so that is the working ceiling.
    translated = {"model": model, "messages": payload["messages"], "stream": False,
                  "thinking": {"type": "enabled"},
                  "max_tokens": payload.get("max_tokens", int(os.environ.get("YJX_DEEPSEEK_MAX_TOKENS", "65536")))}
    for key in ("tools", "tool_choice", "parallel_tool_calls"):
        if key in payload:
            translated[key] = payload[key]
    if "tools" in translated or "tool_choice" in translated:
        # deepseek-flash thinks by default, but forced tool choice rejects thinking mode.
        translated["thinking"] = {"type": "disabled"}
    return json.dumps(translated, ensure_ascii=False, allow_nan=False).encode("utf-8")


def receipt_from_wire(body, content_type, expected_model=MODEL):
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
    if len(receipts) != 1 or receipts[0].get("model") != expected_model:
        raise AccountingError("missing_duplicate_or_wrong_model_usage")
    packet, usage = receipts[0], receipts[0]["usage"]
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if type(usage.get(key)) is not int or usage[key] < 0:
            raise AccountingError("invalid_usage")
    if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
        raise AccountingError("inconsistent_usage")
    if not isinstance(packet.get("id"), str) or not packet["id"]:
        raise AccountingError("missing_bridge_request_id")
    return {"bridge_request_id": packet["id"], "usage": usage, "model": expected_model}


class Ledger:
    def __init__(self, path, limit=512000, cost_basis="codex_subscription_jsonl_tokens"):
        self.path, self.limit = path, limit
        self.lock = threading.RLock()
        if not path.exists():
            write_json(path, {"limit": limit, "total": 0, "receipts": [], "inflight": None,
                              "unknown": False, "overshoot": 0, "retry_pending": False,
                              "retry_exhausted": False, "usage_retries": 0,
                              "unresolved_count": 0, "unresolved_tokens": 0,
                              "budget_semantics": "stop_at_confirmed_request_boundary",
                              "cost_basis": cost_basis, "api_usd": None})
        if self.read()["limit"] != limit:
            raise AccountingError("budget_configuration_changed")
        self.check()

    def read(self):
        return read_json(self.path)

    def check(self):
        value = self.read()
        if value["inflight"]:
            raise AccountingError("usage_unresolved_no_retry")
        if unresolved_exhausted(value):
            raise AccountingError("usage_unresolved_no_retry")
        if value["total"] >= value["limit"]:
            raise AccountingError("budget_exhausted")
        return value

    def begin(self, body, model=MODEL):
        with self.lock:
            value = self.check()
            if value["limit"] >= 65536:
                previous = [entry["usage"]["total_tokens"] for entry in value["receipts"]
                            if entry.get("usage") is not None]
                reservation = max(65536, len(body) + 16384, 2 * max(previous, default=0))
                if value["limit"] - value["total"] < reservation:
                    value["admission_rejected"] = {"reason": "insufficient_conservative_reserve",
                        "reserved_estimate": reservation, "remaining": value["limit"] - value["total"],
                        "provider_hard_cap": False, "time": time.time()}
                    write_json(self.path, value)
                    raise AccountingError("insufficient_conservative_reserve_no_request_sent")
            row = {"id": uuid.uuid4().hex, "started_at": time.time(), "model": model,
                   "request_sha256": hashlib.sha256(body).hexdigest()}
            # Conservative prompt-side charge used only if the response is lost.
            # A byte-level upper bound, never a fabricated completion count.
            row["prompt_tokens_estimate"] = len(body)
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
                # Charge the prompt side, which the provider certainly received,
                # and leave only the completion side unresolved. The row keeps
                # usage=None so no fabricated total is ever reported.
                charged = int(value["inflight"].get("prompt_tokens_estimate") or 0)
                value["total"] += charged
                value["unresolved_count"] = int(value.get("unresolved_count", 0)) + 1
                value["unresolved_tokens"] = int(value.get("unresolved_tokens", 0)) + charged
                row.update(usage=None, failure=failure, charged_prompt_tokens=charged,
                           accounting="completion_side_unresolved")
            value["receipts"].append(row)
            value["inflight"] = None
            value["overshoot"] = max(0, value["total"] - value["limit"])
            write_json(self.path, value)
            return value


class BudgetProxy:
    def __init__(self, ledger, bridge_key, upstream="http://127.0.0.1:18723/v1",
                 model=MODEL, provider="codex"):
        allowed = {"codex": "http://127.0.0.1:18723/v1", "deepseek": "https://api.deepseek.com/v1"}
        if provider not in allowed or upstream != allowed[provider] or len(bridge_key) < 24:
            raise ValueError("Fixed upstream and env-only credential required")
        if provider == "codex" and model != MODEL:
            raise ValueError("Codex route is fixed to gpt-6.1-sol")
        if provider == "deepseek" and not model.startswith("deepseek-"):
            raise ValueError("DeepSeek route requires a deepseek model id")
        self.ledger, self.key, self.token = ledger, bridge_key, secrets.token_urlsafe(32)
        self.model, self.provider = model, provider
        self.upstream = upstream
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
                    if (len(body) != size or payload.get("model") != owner.model
                            or payload.get("reasoning_effort", "high") != "high"):
                        raise AccountingError("fixed_model_policy_violation")
                    # Reject, do not silently rewrite model/sampling controls.
                    if payload.get("temperature") is not None or payload.get("top_p") is not None:
                        raise AccountingError("unsupported_sampling_control")
                    identifier = owner.ledger.begin(body, owner.model)
                    injection = getattr(owner, "injection", None)
                    if injection is not None:
                        from memory import record_injection
                        contents = [message.get("content") for message in payload.get("messages", [])]
                        texts = [content for content in contents if isinstance(content, str)]
                        texts += [part.get("text", "") for content in contents if isinstance(content, list)
                                  for part in content if isinstance(part, dict)]
                        if injection.text and any(injection.text in text for text in texts):
                            record_injection(injection, actual_text=injection.text, request_id=identifier)
                    wire, content_type = owner.forward(body)
                    if len(wire) > 32 * 1024 * 1024:
                        raise AccountingError("response_too_large")
                    receipt = receipt_from_wire(wire, content_type, owner.model)
                    state = owner.ledger.finish(identifier, receipt)
                    settled = True
                    if state["unknown"] or state["overshoot"] or unresolved_exhausted(state):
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

    def forward(self, body):
        """The fixed upstream transport; offline protocol tests override this seam."""
        outgoing = upstream_body(self.provider, self.model, body)
        request = urllib.request.Request(self.upstream + "/chat/completions", data=outgoing,
            headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=1000) as response:
            content_type = response.headers.get("Content-Type", "")
            socket = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
            if socket is not None:
                # Non-streaming requests send nothing until generation finishes,
                # so this is a whole-generation timeout, not an inter-chunk one.
                # At 64k completion tokens a single turn was measured well past
                # 180s, which surfaced as TimeoutError and voided the episode.
                # The 900s read deadline below remains the hard bound.
                socket.settimeout(float(os.environ.get("YJX_UPSTREAM_READ_TIMEOUT", "780")))
            stream = "text/event-stream" in content_type
            chunks, total = [], 0
            deadline = time.monotonic() + 900
            while total <= 32 * 1024 * 1024:
                if time.monotonic() > deadline:
                    raise AccountingError("upstream_read_deadline_exceeded")
                chunk = response.read(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                wire = b"".join(chunks)
                if stream:
                    if b"data: [DONE]" in wire or b"data:[DONE]" in wire:
                        break
                else:
                    try:
                        parsed = json.loads(wire)
                    except ValueError:
                        continue
                    if isinstance(parsed, dict) and parsed.get("usage") is not None:
                        break
            return b"".join(chunks), content_type

    def call_model(self, request):
        """Trusted review callback through THIS task's proxy, never direct upstream.

        The HTTP handler is the sole ledger writer. Returning a response does not
        book it a second time; the reviewer's audit links the bridge request ID.
        """
        if (not isinstance(request, dict) or request.get("model") != self.model
                or request.get("reasoning_effort") != "high" or request.get("stream") is True):
            raise ValueError("Static review requires the fixed model/high and a JSON response")
        body = json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8")
        outgoing = urllib.request.Request(self.url + "/chat/completions", data=body,
            headers={"Authorization": "Bearer " + self.token, "Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(outgoing, timeout=1100) as response:
                wire = response.read(32 * 1024 * 1024 + 1)
                content_type = response.headers.get("Content-Type", "")
        except (urllib.error.URLError, TimeoutError) as error:
            # The proxy records any dispatched request even if its caller loses
            # the response. Do not expose provider bodies or retry automatically.
            raise AccountingError("static_review_proxy_response_unavailable:" + type(error).__name__) from None
        if len(wire) > 32 * 1024 * 1024 or "text/event-stream" in content_type:
            raise AccountingError("static_review_requires_bounded_json")
        receipt = receipt_from_wire(wire, content_type, self.model)
        state = self.ledger.read()
        matches = [row for row in state["receipts"]
                   if row.get("bridge_request_id") == receipt["bridge_request_id"]]
        if (state["unknown"] or state["inflight"] or state["overshoot"] or unresolved_exhausted(state)
                or len(matches) != 1
                or matches[0].get("request_sha256") != hashlib.sha256(body).hexdigest()
                or matches[0].get("usage") != receipt["usage"]):
            raise AccountingError("static_review_receipt_not_settled_in_task_ledger")
        return json.loads(wire)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
