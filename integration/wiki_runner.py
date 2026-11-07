"""Upstream static Wiki retrieval; only its no-tools Pi intent endpoint is adapted."""
import importlib
import json
import os
from pathlib import Path
import sys

from .common import ROOT, agent_environment
from .adapters import pi_command


def main():
    from .resources import verify
    verify()
    store = ROOT / "integration/resources/gpu-wiki"
    sys.path[:0] = [str(ROOT / "vendor/atrex-kernel-agent/src"), str(store / "tools")]
    from aka.light.agent.runtime.process import run_bounded
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    query = importlib.import_module("query_nl")
    query.agent_launch.SUPPORTED = ("pi",)
    query.agent_launch.DEFAULT_CLI = "pi"
    os.environ[query.BRIDGE_CLI_ENV] = "pi"

    def run_json(cli, prompt, workspace, timeout):
        environment = agent_environment(os.environ)
        # This store-blind auxiliary has no Supervisor tool transport and no GPU.
        environment = {k: v for k, v in environment.items()
                       if not k.startswith(("ATREX_AKA_RUNTIME", "ATREX_EPISODE", "ATREX_TELEMETRY"))}
        environment.pop("ATREX_WIKI_TASK_ID", None)
        environment.update(ATREX_AGENT_CLI="pi", ATREX_AGENT_SANDBOX="bwrap")
        stdout, stderr, code, timed_out = run_bounded(pi_command([prompt], wiki=True),
                                                    cwd=workspace, timeout=timeout, env=environment)
        messages = [json.loads(line).get("message", {}) for line in stdout.splitlines()
                    if line.startswith("{") and json.loads(line).get("type") == "message_end"]
        assistant = [m for m in messages if m.get("role") == "assistant"]
        if not assistant or assistant[-1].get("stopReason") in {"error", "aborted"}:
            return "", stderr, code or 1, timed_out
        text = "".join(b.get("text", "") for b in assistant[-1]["content"] if b["type"] == "text")
        return json.dumps({"result": text}), stderr, code, timed_out

    query.agent_launch.run_json = run_json
    return query.main([payload["request"], "--store-root", str(store), "--agent-cli", "pi",
                       "--max-bytes", "65536", "--max-records", "20", "--timeout", "600"])


if __name__ == "__main__":
    raise SystemExit(main())
