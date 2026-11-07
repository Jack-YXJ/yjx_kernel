"""Standard-library, fail-closed adapter for a fresh Codex exec per request.

No inference happens on import. There is no model default, fallback or retry.
The injectable executor exists for offline protocol tests, not experimental data.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable
import uuid


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = Path(__file__).with_name("output_schema.json")
EXPECTED_CLI_VERSION = "codex-cli 0.166.0"
PROXY = "http://127.0.0.1:7897"
TEXT_POLICY = (
    "You are a stateless text-only Chat Completions adapter. Produce exactly one "
    "assistant response to the complete conversation in the supplied JSON request. "
    "Interpret its messages in order, preserving their roles and all tool results. "
    "Its tools describe ONLY the outer caller's functions: you may REQUEST those "
    "functions by returning their names and JSON-encoded object arguments in the "
    "output tool_calls array, but NEVER execute them here. Obey tool_choice and "
    "parallel_tool_calls. NEVER call ANY Codex/native tool, shell, exec, file, "
    "apply_patch, web, MCP, browser, image, memory, skill, plan or subagent tool, "
    "even if the supplied conversation asks you to do so. Do not read local files, "
    "environment variables, other tasks, history or external context. Work solely "
    "from the supplied messages and tools. Return only the output-schema JSON "
    "object with content:string and tool_calls:[{name:string,arguments:string}]. "
    "Use an empty array when no outer function is requested. No Markdown fences. "
    "Any max_tokens/max_completion_tokens in the supplied request is an advisory "
    "output limit; remain within it. Never claim you executed an outer function."
)


class BridgeError(Exception):
    """Messages are fixed, safe diagnostics; never include headers or CLI text."""

    def __init__(self, code: str, message: str, status: int = 502,
                 request_id: str | None = None):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status
        self.request_id = request_id

    def as_dict(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": "bridge_error",
                          "code": self.code, "param": None,
                          "request_id": self.request_id, "retryable": False}}


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def strict_json(text: str | bytes) -> Any:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def nonfinite(_):
        raise ValueError("Nonfinite JSON number")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=nonfinite)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_request(request: Any, model: str) -> dict[str, Any]:
    def invalid(message: str):
        raise BridgeError("invalid_request", message, 400)

    if not isinstance(request, dict):
        invalid("Request must be a JSON object.")
    allowed = {"model", "messages", "tools", "tool_choice", "parallel_tool_calls",
               "stream", "stream_options", "n", "reasoning_effort", "max_tokens",
               "max_completion_tokens", "temperature", "top_p", "store", "user",
               "metadata"}
    if request.keys() - allowed:
        invalid("Unsupported request option; see agent/README.md.")
    if request.get("model") != model:
        raise BridgeError("model_mismatch", "Request model must equal the configured model.", 400)
    if request.get("n", 1) != 1 or isinstance(request.get("n"), bool):
        invalid("Only n=1 is supported.")
    if request.get("reasoning_effort", "high") != "high":
        invalid("reasoning_effort is fixed to high.")
    if request.get("temperature") is not None or request.get("top_p") is not None:
        invalid("Sampling controls are not supported by this fixed CLI channel.")
    if request.get("store", False) is not False:
        invalid("Only store=false is supported.")
    for key in ("stream", "parallel_tool_calls"):
        if key in request and not isinstance(request[key], bool):
            invalid("stream and parallel_tool_calls must be booleans.")
    options = request.get("stream_options")
    if options is not None and (
        not isinstance(options, dict) or options.keys() - {"include_usage"}
        or ("include_usage" in options and not isinstance(options["include_usage"], bool))
    ):
        invalid("Invalid stream_options.")
    for key in ("max_tokens", "max_completion_tokens"):
        if key in request and (type(request[key]) is not int or request[key] <= 0):
            invalid("Output token limits must be positive integers.")
    if ("max_tokens" in request and "max_completion_tokens" in request
            and request["max_tokens"] != request["max_completion_tokens"]):
        invalid("Conflicting output token limits.")
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        invalid("messages must be a nonempty array.")
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {
            "system", "developer", "user", "assistant", "tool"
        }:
            invalid("Invalid message role.")
        content = message.get("content")
        if isinstance(content, list):
            if not all(isinstance(part, dict) and part.get("type") == "text"
                       and isinstance(part.get("text"), str) for part in content):
                invalid("Only text content parts are supported.")
        elif not isinstance(content, str) and not (
            content is None and message["role"] == "assistant" and message.get("tool_calls")
        ):
            invalid("Messages require text content or assistant tool_calls.")
        if message["role"] == "tool" and not isinstance(message.get("tool_call_id"), str):
            invalid("Tool result messages require tool_call_id.")
    tools = request.get("tools", [])
    if not isinstance(tools, list):
        invalid("tools must be an array.")
    names = []
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            invalid("Only function tools are supported.")
        function = tool.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            invalid("Invalid function definition.")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", function["name"]):
            invalid("Invalid function name.")
        if "parameters" in function and not isinstance(function["parameters"], dict):
            invalid("Function parameters must be a JSON schema object.")
        names.append(function["name"])
    if len(set(names)) != len(names):
        invalid("Function names must be unique.")
    choice = request.get("tool_choice", "auto")
    if isinstance(choice, dict):
        if (choice.get("type") != "function" or not isinstance(choice.get("function"), dict)
                or choice["function"].get("name") not in names):
            invalid("Forced tool_choice must name a supplied function.")
    elif not isinstance(choice, str) or choice not in {"auto", "none", "required"}:
        invalid("Invalid tool_choice.")
    if choice == "required" and not tools:
        invalid("tool_choice=required needs tools.")
    try:
        # Also prevents nonfinite values and non-JSON objects in direct Python calls.
        return strict_json(json_text(request))
    except (TypeError, ValueError, RecursionError):
        invalid("Request is not valid finite JSON.")


def build_prompt(request: dict[str, Any]) -> str:
    model_request = {key: value for key, value in request.items() if key not in {"metadata", "user"}}
    return TEXT_POLICY + "\n\nComplete outer conversation and model options follow:\n" + json_text(model_request)


def openai_usage(usage: Any) -> dict[str, Any]:
    if not isinstance(usage, dict):
        raise BridgeError("missing_usage", "Terminal turn.completed usage is missing.")
    for key in ("input_tokens", "output_tokens"):
        if type(usage.get(key)) is not int or usage[key] < 0:
            raise BridgeError("invalid_usage", "Terminal usage lacks valid token counts.")
    result = {"prompt_tokens": usage["input_tokens"],
              "completion_tokens": usage["output_tokens"],
              "total_tokens": usage["input_tokens"] + usage["output_tokens"]}
    for source, target, key, upper in (
        ("cached_input_tokens", "prompt_tokens_details", "cached_tokens", "input_tokens"),
        ("reasoning_output_tokens", "completion_tokens_details", "reasoning_tokens", "output_tokens"),
    ):
        if source in usage:
            value = usage[source]
            if type(value) is not int or not 0 <= value <= usage[upper]:
                raise BridgeError("invalid_usage", "Terminal usage has inconsistent token counts.")
            result[target] = {key: value}
    return result


def walk_dicts(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk_dicts(child)


@dataclass
class Audit:
    usage: dict | None = None
    usage_events: list = field(default_factory=list)
    reported_models: list = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    final_text: str | None = None
    thread_id: str | None = None

    def reject(self, code: str):
        if code not in self.violations:
            self.violations.append(code)

    @property
    def model_disclosure(self):
        return "reported_in_usage_events" if self.reported_models else "actual_server_version_not_disclosed"


def audit_jsonl(stdout: bytes, model: str) -> Audit:
    audit = Audit()
    try:
        lines = stdout.decode("utf-8", errors="strict").splitlines()
    except UnicodeDecodeError:
        audit.reject("invalid_jsonl")
        lines = stdout.decode("utf-8", errors="replace").splitlines()
    events = []
    completed = []
    started = 0
    for index, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            event = strict_json(line)
        except (ValueError, RecursionError):
            audit.reject("invalid_jsonl")
            continue
        if not isinstance(event, dict):
            audit.reject("invalid_jsonl")
            continue
        events.append(event)
        kind = event.get("type")
        nodes = list(walk_dicts(event))
        if any("usage" in node or "token_count" in str(node.get("type", ""))
               or "usage" in str(node.get("type", "")) for node in nodes):
            audit.usage_events.append({"line": index, "event": event})
            for node in nodes:
                if "model" in node:
                    audit.reported_models.append(node["model"])
                    if node["model"] != model:
                        audit.reject("model_mismatch")
        if kind == "thread.started":
            if audit.thread_id is not None or not isinstance(event.get("thread_id"), str):
                audit.reject("invalid_lifecycle")
            audit.thread_id = event.get("thread_id")
        elif kind == "turn.started":
            started += 1
        elif kind in {"item.started", "item.updated", "item.completed"}:
            item = event.get("item")
            # An allowlist deliberately rejects new/unknown execution item types.
            if not isinstance(item, dict) or item.get("type") not in {"agent_message", "reasoning"}:
                audit.reject("inner_tool_use")
            elif kind == "item.completed" and item["type"] == "agent_message":
                if not isinstance(item.get("text"), str):
                    audit.reject("invalid_output")
                else:
                    audit.final_text = item["text"]
        elif kind == "turn.completed":
            completed.append(event)
        elif kind in {"turn.failed", "error"}:
            audit.reject("cli_error_event")
        else:
            audit.reject("unsupported_event")
    if started != 1 or len(completed) > 1 or audit.thread_id is None:
        audit.reject("invalid_lifecycle")
    if completed:
        audit.usage = completed[-1].get("usage")
        if events[-1] is not completed[-1]:
            audit.reject("nonterminal_completion")
    try:
        openai_usage(audit.usage)
    except BridgeError as error:
        audit.reject(error.code)
    if audit.final_text is None:
        audit.reject("missing_output")
    return audit


def decode_output(text: str, request: dict) -> dict:
    try:
        output = strict_json(text)
        if (not isinstance(output, dict) or set(output) != {"content", "tool_calls"}
                or not isinstance(output["content"], str) or not isinstance(output["tool_calls"], list)):
            raise ValueError("Invalid output shape")
        names = {tool["function"]["name"] for tool in request.get("tools", [])}
        for call in output["tool_calls"]:
            if (not isinstance(call, dict) or set(call) != {"name", "arguments"}
                    or not isinstance(call["name"], str) or call["name"] not in names
                    or not isinstance(call["arguments"], str)
                    or not isinstance(strict_json(call["arguments"]), dict)):
                raise ValueError("Invalid outer tool call")
        calls = output["tool_calls"]
        choice = request.get("tool_choice", "auto")
        if (choice == "none" and calls) or (choice == "required" and not calls):
            raise ValueError("tool_choice violation")
        if isinstance(choice, dict) and (not calls or any(
            call["name"] != choice["function"]["name"] for call in calls
        )):
            raise ValueError("Forced function violation")
        if request.get("parallel_tool_calls") is False and len(calls) > 1:
            raise ValueError("Parallel functions disallowed")
        if not output["content"] and not calls:
            raise ValueError("Empty result")
        return output
    except (ValueError, TypeError, KeyError, RecursionError):
        raise BridgeError("invalid_output", "CLI output failed structured-response validation.") from None


@dataclass(frozen=True)
class BackendConfig:
    model: str
    codex_bin: Path
    log_root: Path = PROJECT_ROOT / "runs" / "model-requests"
    timeout_seconds: float = 600

    def __post_init__(self):
        if not isinstance(self.model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}", self.model):
            raise ValueError("An explicit, nonempty model identifier is required")
        if not math.isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 600:
            raise ValueError("Request timeout must be in (0, 600] seconds")
        object.__setattr__(self, "codex_bin", Path(self.codex_bin).resolve())
        object.__setattr__(self, "log_root", Path(self.log_root).resolve())
        if not self.log_root.is_relative_to(PROJECT_ROOT):
            raise ValueError("Evidence directory must stay inside yjx_kernel")
        if os.name == "nt" and self.codex_bin.suffix.lower() != ".exe":
            raise ValueError("On Windows pass the native codex.exe, not a shell shim")


def child_environment(environ=None) -> dict[str, str]:
    source = os.environ if environ is None else environ
    allowed = {"SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "PATHEXT", "TEMP", "TMP",
               "USERPROFILE", "HOME", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA",
               "PROGRAMDATA", "CODEX_HOME", "LANG", "LC_ALL", "SSL_CERT_FILE", "SSL_CERT_DIR"}
    result = {key: value for key, value in source.items() if key.upper() in allowed}
    # No API keys, endpoint overrides, bridge secret, or desktop nested-agent settings.
    result.update(HTTP_PROXY=PROXY, HTTPS_PROXY=PROXY, http_proxy=PROXY, https_proxy=PROXY,
                  NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    return result


def build_command(config: BackendConfig, workdir: Path) -> list[str]:
    command = [str(config.codex_bin), "exec", "--ignore-user-config", "--ephemeral",
               "--json", "--skip-git-repo-check", "--color", "never", "-s", "read-only",
               "--model", config.model, "--output-schema", str(SCHEMA_PATH), "-C", str(workdir)]
    settings = {
        "model_provider": "openai", "forced_login_method": "chatgpt",
        "service_tier": "default", "features.fast_mode": False, "features.ultrafast_mode": False,
        "model_reasoning_effort": "high", "approval_policy": "never",
        "project_doc_max_bytes": 0, "project_root_markers": [".yjx-request-root"],
        "developer_instructions": TEXT_POLICY, "web_search": "disabled",
        "features.shell_tool": False, "features.view_image": False,
        "features.apps": False, "features.memories": False,
        "features.multi_agent": False, "features.hooks": False,
        "mcp_servers": {},
    }
    for key, value in settings.items():
        # JSON scalar/list encodings used here are valid TOML; empty table uses {}.
        command.extend(["-c", key + "=" + json_text(value)])
    command.append("-")
    return command


@dataclass
class ProcessResult:
    stdout: bytes
    stderr: bytes
    returncode: int | None
    timed_out: bool = False
    cleanup_error: bool = False


def run_process(command, *, input: bytes, cwd: Path, env: dict, timeout: float) -> ProcessResult:
    options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, cwd=cwd, env=env, shell=False, **options)
    try:
        out, err = process.communicate(input=input, timeout=timeout)
        return ProcessResult(out, err, process.returncode)
    except subprocess.TimeoutExpired as expired:
        cleanup_error = False
        if os.name == "nt":
            try:
                killer = subprocess.run([str(Path(env["SYSTEMROOT"]) / "System32" / "taskkill.exe"),
                                         "/PID", str(process.pid), "/T", "/F"],
                                        capture_output=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW)
                cleanup_error = killer.returncode != 0 and process.poll() is None
            except (OSError, subprocess.TimeoutExpired, KeyError):
                cleanup_error = True
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                cleanup_error = process.poll() is None
        if process.poll() is None:
            process.kill()
        try:
            out, err = process.communicate(timeout=5)
        except subprocess.TimeoutExpired as final:
            out, err = final.output or expired.output or b"", final.stderr or expired.stderr or b""
            cleanup_error = True
            # Do not wait indefinitely for a leaked inherited pipe handle.
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
        return ProcessResult(out, err, process.poll(), True, cleanup_error)


class Redactor:
    def __init__(self, environ=None):
        source = os.environ if environ is None else environ
        values = {value for key, value in source.items() if value and re.search(
            r"(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)", key, re.I)}
        self.values = sorted(values, key=len, reverse=True)

    def text(self, text: str) -> str:
        for value in self.values:
            for form in (value, json.dumps(value, ensure_ascii=False)[1:-1], json.dumps(value)[1:-1]):
                text = text.replace(form, "[REDACTED]")
        text = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [REDACTED]", text)
        return re.sub(r'(?i)(authorization\s*[=:]\s*)[^\r\n]+', r'\1[REDACTED]', text)

    def value(self, value):
        if isinstance(value, dict):
            return {key: ("[REDACTED]" if key.lower() in {
                "authorization", "proxy-authorization", "api_key", "access_token", "refresh_token"
            } else self.value(child)) for key, child in value.items()}
        if isinstance(value, list):
            return [self.value(child) for child in value]
        if isinstance(value, str):
            return self.text(value)
        return value


def write_json(path: Path, value, redactor: Redactor):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(redactor.value(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def stderr_event(event):
    print(json_text(event), file=sys.stderr, flush=True)


@dataclass
class Completion:
    request_id: str
    created: int
    model: str
    output: dict
    usage: dict
    evidence_dir: Path

    def response(self) -> dict:
        message = {"role": "assistant", "content": self.output["content"] or None}
        calls = self.output["tool_calls"]
        if calls:
            message["tool_calls"] = [
                {"id": f"call_{self.request_id}_{index}", "type": "function", "function": call}
                for index, call in enumerate(calls)
            ]
        return {"id": "chatcmpl-" + self.request_id, "object": "chat.completion",
                "created": self.created, "model": self.model,
                "choices": [{"index": 0, "message": message, "logprobs": None,
                             "finish_reason": "tool_calls" if calls else "stop"}],
                "usage": openai_usage(self.usage)}


class CodexBackend:
    def __init__(self, config: BackendConfig, *, executor: Callable = run_process,
                 logger: Callable = stderr_event, cli_version: str | None = None):
        self.config, self.executor, self.logger = config, executor, logger
        self.cli_version = cli_version
        self._slot = threading.Lock()
        self._blocked = False

    def complete(self, request: dict, *, wire_sha256: str | None = None) -> Completion:
        request = validate_request(request, self.config.model)
        if not self._slot.acquire(blocking=False):
            raise BridgeError("busy", "Only one model request can run at a time.", 429)
        try:
            if self._blocked:
                raise BridgeError("accounting_blocked", "Previous request has uncertain usage or cleanup; inspect evidence before restart.", 503)
            return self._complete(request, wire_sha256)
        finally:
            self._slot.release()

    def _complete(self, request: dict, wire_sha256: str | None) -> Completion:
        request_id = "req_" + uuid.uuid4().hex
        started, created = time.monotonic(), int(time.time())
        run_dir = self.config.log_root / request_id
        workdir = run_dir / "workspace"
        redactor = Redactor()
        prompt = build_prompt(request).encode("utf-8")
        command = build_command(self.config, workdir)
        metadata = {
            "request_id": request_id, "created": created, "status": "running",
            "model": self.config.model, "provider": "openai", "reasoning_effort": "high",
            "service_tier": "default", "fast_mode": False, "ultrafast_mode": False,
            "cli_version": self.cli_version, "expected_cli_version": EXPECTED_CLI_VERSION,
            "command_argv": command,
            "command_display": subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command),
            "cwd": str(workdir), "request_sha256": sha256(json_text(request).encode("utf-8")),
            "wire_sha256": wire_sha256, "prompt_sha256": sha256(prompt),
            "schema_sha256": sha256(SCHEMA_PATH.read_bytes()),
            "request_options": {key: value for key, value in request.items() if key not in {"messages", "tools", "user", "metadata"}},
            "timeout_seconds": self.config.timeout_seconds, "duration_seconds": None,
            "billing_kind": "chatgpt_subscription", "api_cost_usd": None,
            "pricing_status": "api_price_not_applicable_or_not_disclosed",
            "raw_usage": None, "usage": None,
            "model_disclosure": "actual_server_version_not_disclosed",
            "evidence_redacted": True, "prompt_stored": True,
        }
        error = None
        output = None
        try:
            workdir.mkdir(parents=True, exist_ok=False)
            (workdir / ".yjx-request-root").write_text("isolated request root\n", encoding="utf-8")
            write_json(run_dir / "input.json", request, redactor)
            (run_dir / "prompt.txt").write_text(redactor.text(prompt.decode("utf-8")), encoding="utf-8")
            write_json(run_dir / "request.json", metadata, redactor)
            try:
                result = self.executor(command, input=prompt, cwd=workdir,
                                       env=child_environment(), timeout=self.config.timeout_seconds)
            except OSError:
                raise BridgeError("process_start_failed", "Cannot start the configured native Codex executable.") from None
            # Capture evidence even on timeout, nonzero exit or invalid JSONL.
            for name, data in (("stdout.jsonl", result.stdout), ("stderr.log", result.stderr)):
                (run_dir / name).write_text(redactor.text(data.decode("utf-8", errors="replace")), encoding="utf-8")
            audit = audit_jsonl(result.stdout, self.config.model)
            metadata.update(returncode=result.returncode, timed_out=result.timed_out,
                            cleanup_error=result.cleanup_error, stdout_sha256=sha256(result.stdout),
                            stderr_sha256=sha256(result.stderr), raw_usage=audit.usage,
                            usage_events=audit.usage_events, reported_models=audit.reported_models,
                            model_disclosure=audit.model_disclosure, violations=audit.violations,
                            thread_id=audit.thread_id)
            try:
                metadata["usage"] = openai_usage(audit.usage)
            except BridgeError:
                self._blocked = True
            if result.cleanup_error or result.timed_out:
                self._blocked = True
            if result.timed_out:
                raise BridgeError("codex_timeout", "Codex exceeded the bounded request timeout; inspect retained evidence.", 504)
            if result.returncode != 0:
                raise BridgeError("codex_nonzero_exit", "Codex exited unsuccessfully; inspect retained evidence.")
            if audit.violations:
                raise BridgeError(audit.violations[0], "Codex JSONL audit failed; inspect retained evidence.")
            output = decode_output(audit.final_text, request)
            limit = request.get("max_completion_tokens", request.get("max_tokens"))
            if limit is not None and audit.usage["output_tokens"] > limit:
                raise BridgeError("output_limit_exceeded", "Actual output usage exceeded the advisory token limit.")
            write_json(run_dir / "output.json", output, redactor)
        except BridgeError as caught:
            error = caught
        except (OSError, ValueError, RecursionError):
            self._blocked = True
            error = BridgeError("evidence_or_protocol_failure", "Evidence could not be persisted or protocol processing failed.", 500)
        finally:
            metadata.update(duration_seconds=round(time.monotonic() - started, 6),
                            status="error" if error else "completed", error_code=error.code if error else None)
            try:
                write_json(run_dir / "request.json", metadata, redactor)
            except OSError:
                self._blocked = True
                error = BridgeError("evidence_write_failed", "Cannot retain request evidence; backend blocked.", 500)
            self.logger(redactor.value({"event": "model_request_finished", "request_id": request_id,
                                       "status": "error" if error else "completed",
                                       "error_code": error.code if error else None,
                                       "model": self.config.model, "usage": metadata["usage"],
                                       "request_sha256": metadata["request_sha256"],
                                       "duration_seconds": metadata["duration_seconds"],
                                       "billing_kind": "chatgpt_subscription", "api_cost_usd": None,
                                       "evidence_dir": str(run_dir)}))
        if error:
            error.request_id = request_id
            raise error
        return Completion(request_id, created, self.config.model, output, audit.usage, run_dir)


def probe_cli(config: BackendConfig) -> str:
    result = run_process([str(config.codex_bin), "--version"],
                         input=b"", cwd=PROJECT_ROOT, env=child_environment(), timeout=10)
    version = result.stdout.decode("utf-8", errors="replace").strip()
    if result.timed_out or result.returncode != 0 or version != EXPECTED_CLI_VERSION:
        raise BridgeError("unsupported_cli", "The bridge requires native codex-cli 0.166.0.", 500)
    return version
