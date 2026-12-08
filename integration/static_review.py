"""Trusted inbound static gate; the separate reviewer owns prompts and task cache."""
from __future__ import annotations

from pathlib import Path
import json

from .common import digest, write_json


def bind_reviewer(proxy, task_root, config):
    """Adapt the real agent.runtime_review helper to a task-owned Executor."""
    task_root = Path(task_root)

    def review_source(*, source, reference, contract, findings):
        from agent.runtime_review import review_static
        from harness.contract import canonical_hash
        supported_domain = {key: value for key, value in contract["input_rule"].items()
                            if key != "references"}
        numerical_contract = {key: value for key, value in contract.items()
                              if key not in {"input_rule", "freeze_status"}}
        numerical_contract["harness_contract_sha256"] = canonical_hash(contract)
        grouped = {}
        for finding in findings:
            identity = (finding["line"], finding["code"])
            if identity in grouped:
                grouped[identity]["detail"] += "; " + finding["detail"]
            else:
                grouped[identity] = dict(finding)
        result = review_static(
            task_id=config["task_id"] + ":" + task_root.name,
            source=source, source_id=digest(source), reference=reference.decode("utf-8"),
            reference_id=digest(reference), contract_id=canonical_hash(contract),
            supported_domain=json.dumps(supported_domain, sort_keys=True),
            numerical_contract=json.dumps(numerical_contract, sort_keys=True), findings=list(grouped.values()),
            call_model=proxy.call_model, audit_dir=task_root / "runtime-review", model=proxy.model)
        # The helper keeps every rationale privately. The optimizer only gets a
        # gate decision; harness receives its exact minimal hash-bound review.
        return result["review"]

    return review_source


class StaticGateRejected(ValueError):
    """A negative/uncertain gate decision, without optimization advice."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def check_source(source, problem, config, directory, *, reviewer=None, anchor=False):
    from harness.contract import EvidenceError, load_contract
    from harness.static_check import scan, require_clear
    directory = Path(directory)
    source_hash = digest(source)
    if anchor:
        if source != (problem["source"] + "\nModelNew = Model\n").encode():
            raise ValueError("Only the exact mechanical reference may bypass candidate static review")
        write_json(directory / "static-gate.json", {"decision": "reference_anchor", "source_sha256": source_hash})
        return None
    findings = scan(source.decode("utf-8"))
    write_json(directory / "static-findings.json", findings)
    if any(item["severity"] == "reject" for item in findings):
        write_json(directory / "static-gate.json", {"decision": "reject", "source_sha256": source_hash,
            "reason": "hard_static_reject", "model_called": False})
        raise StaticGateRejected("hard_static_reject")
    pending = [item for item in findings if item["severity"] == "review"]
    review = None
    if pending:
        if reviewer is None:
            raise RuntimeError("Task-accounted static reviewer is unavailable; no model or GPU fallback")
        contract = load_contract(config["harness_config"])
        # No condition/order/run labels or other candidates enter this callback.
        # The callback's helper records usage and a hash-bound decision privately.
        try:
            review = reviewer(source=source, reference=problem["source"].encode(),
                              contract=contract, findings=findings)
        except Exception as error:
            write_json(directory / "static-gate.json", {"decision": "error", "source_sha256": source_hash,
                "error_type": type(error).__name__, "audit": "task-owned runtime review records"})
            raise RuntimeError("Task-accounted static review failed; inspect trusted audit") from None
        try:
            require_clear(findings, source_hash, review)
        except (EvidenceError, TypeError, KeyError, AttributeError):
            write_json(directory / "static-gate.json", {"decision": "not_approved", "source_sha256": source_hash,
                "reason": "static_review_rejected_or_uncertain"})
            raise StaticGateRejected("static_review_rejected_or_uncertain") from None
        write_json(directory / "static-review.json", review)
    else:
        require_clear(findings, source_hash)
    write_json(directory / "static-gate.json", {"decision": "approved", "source_sha256": source_hash,
        "review_required": bool(pending), "review_sha256": digest((directory / "static-review.json").read_bytes())
        if review is not None else None, "scope": "static_gate_only_not_final_verification"})
    return review
