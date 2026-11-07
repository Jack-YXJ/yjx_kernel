"""Rule/random retrieval from one sealed pool, with exact token and injection receipts."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Callable

from .schema import LIBRARY_VERSION, canonical, digest, identifier, integer, string_list
from .store import Snapshot, record_key, source_closure


RENDER_VERSION = "full-json-card-v1"
RULE_VERSION = "family-2-bottleneck-1-v1"
RANDOM_VERSION = "sha256-seeded-permutation-v1"


def _ref(row, sources):
    tasks, complete = sources[record_key(row)]
    return {"record_id": row["record_id"], "version": row["version"],
            "source_task_ids": list(tasks), "sources_complete": complete,
            "declared_source_task_ids": row["source_task_ids"], "lineage": row["lineage"],
            "record_sha256": digest(canonical(row))}


def _hardware_matches(actual, requested):
    if isinstance(requested, dict):
        return isinstance(actual, dict) and all(
            key in actual and _hardware_matches(actual[key], value)
            for key, value in requested.items())
    return actual is not None and actual == requested


def _check_hardware_filter(value):
    if not isinstance(value, dict) or set(value) - {"vendor", "model", "architecture", "software"}:
        raise ValueError("hardware filter must use hardware schema fields")

    def check(item):
        if isinstance(item, dict):
            for key, child in item.items():
                identifier(key, "hardware filter key")
                check(child)
        elif item is None:
            raise ValueError("Unknown hardware cannot be an exact filter")

    check(value)
    canonical(value)


@dataclass(frozen=True)
class EligiblePool:
    """Produced by prepare_pool; JSON storage prevents external mutation."""

    _json: str

    @property
    def pool_id(self):
        return "sha256:" + digest(self._json)

    def to_dict(self):
        return json.loads(self._json)


def prepare_pool(snapshot: Snapshot, *, current_task_id, family=None, bottleneck=None,
                 hardware=None, prerequisites=None, excluded_task_ids=(), shape=None):
    """Seal eligibility BEFORE relevance ranking. C2 and C3 share this exact object."""
    identifier(current_task_id, "current_task_id")
    for key, value in (("family", family), ("bottleneck", bottleneck)):
        if value is not None:
            identifier(value, key)
    if isinstance(excluded_task_ids, str):
        raise ValueError("excluded_task_ids must be a sequence, not one string")
    excluded_task_ids = list(excluded_task_ids)
    string_list(excluded_task_ids, "excluded_task_ids")
    string_list(prerequisites, "prerequisites")
    if hardware is not None:
        _check_hardware_filter(hardware)
    if shape is not None and not isinstance(shape, dict):
        raise ValueError("shape must be an object or null")
    query = {"current_task_id": current_task_id, "family": family, "bottleneck": bottleneck,
             "hardware": hardware, "prerequisites": prerequisites,
             "excluded_task_ids": sorted(excluded_task_ids), "shape": shape,
             "shape_policy": "audit-only; task-ID exclusions always apply"}
    sources = source_closure(snapshot.records())
    eligible, refs, excluded = [], [], []
    for row in snapshot.records(active_only=True):
        ref = _ref(row, sources)
        tasks = set(ref["source_task_ids"])
        reasons = []
        if current_task_id in tasks:
            reasons.append("current_task_source")
        if tasks.intersection(excluded_task_ids):
            reasons.append("explicitly_excluded_source")
        if not ref["sources_complete"] or not tasks:
            reasons.append("unknown_or_empty_sources")
        if row["outcome"] not in ("success", "failure"):
            reasons.append("unknown_outcome")
        if hardware is not None and not _hardware_matches(row["hardware"], hardware):
            reasons.append("hardware_not_confirmed")
        if prerequisites is not None and (row["prerequisites"] is None
                                          or not set(row["prerequisites"]) <= set(prerequisites)):
            reasons.append("prerequisites_not_confirmed")
        if reasons:
            excluded.append({**ref, "reasons": reasons})
        else:
            eligible.append(row)
            refs.append(ref)
    return EligiblePool(canonical({"snapshot_id": snapshot.snapshot_id, "query": query,
                                   "eligible_records": eligible, "eligible": refs,
                                   "excluded": excluded}))


@dataclass(frozen=True)
class TokenCounter:
    """Callback must count this exact string with the pinned model tokenizer."""

    tokenizer_id: str
    callback: Callable[[str], int]

    def __post_init__(self):
        identifier(self.tokenizer_id, "tokenizer_id")
        if not callable(self.callback):
            raise ValueError("token callback must be callable")

    def count(self, text):
        count = self.callback(text)
        integer(count, "token callback result")
        if (text == "" and count != 0) or (text != "" and count == 0):
            raise ValueError("Counter must return 0 exactly for empty memory text")
        return count


def render_cards(rows):
    """The complete memory fragment, including its wrapper, is the counting unit."""
    if not rows:
        return ""
    return "<experience>\n" + canonical({"cards": rows}) + "\n</experience>"


class TokenMatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class Injection:
    _audit_json: str
    _audit_path: str

    @property
    def audit(self):
        return json.loads(self._audit_json)

    @property
    def text(self):
        return self.audit["injection_text"]

    @property
    def ready(self):
        return self.audit["ready"]

    @property
    def token_count(self):
        return self.audit["token_count"]

    @property
    def receipt_id(self):
        return "sha256:" + digest(self._audit_json)

    def require_ready(self):
        if not self.ready:
            raise TokenMatchError(self.audit["token_match"]["reason"])
        return self.text

    def require_model_ready(self, model_id):
        """Production gate: exact test-token counts do not establish model compatibility."""
        text = self.require_ready()
        audit = self.audit
        if audit["condition"] == "C0":
            return text
        binding = audit.get("tokenizer_binding", {})
        if (not audit.get("production_ready") or not binding.get("model_match_verified")
                or binding.get("model_id") != model_id):
            raise ValueError("No verified tokenizer mapping for the requested model")
        return text

    def require_registered_ready(self, tokenizer_id):
        """Gate for an explicitly preregistered counter; does not assert provider equality."""
        text = self.require_ready()
        audit = self.audit
        if audit["condition"] == "C0":
            return text
        if not audit.get("registered_counter_ready") or audit.get("tokenizer_id") != tokenizer_id:
            raise ValueError("No registered tokenizer contract for this injection")
        return text


def _append_audit(path, event):
    path = Path(path)
    if path.suffix != ".jsonl":
        raise ValueError("Use a dedicated .jsonl audit file")
    event = {**event, "time_utc": datetime.now(timezone.utc).isoformat()}
    # Single-writer log. An I/O failure propagates; no unaudited result is returned.
    with path.open("a", encoding="utf-8", newline="\n") as output:
        output.write(canonical(event) + "\n")
    return event


def _score(row, query):
    return (2 * int(query["family"] is not None and row["family"] == query["family"])
            + int(query["bottleneck"] is not None
                  and row["bottleneck"]["label"] == query["bottleneck"]))


def retrieve(pool: EligiblePool, condition, *, token_budget, audit_path, counter=None,
             max_cards=3, seed=None, reference=None, mode="strict", protocol=None,
             tokenizer_binding=None):
    """Prepare + log an injection. C3 mismatch is logged and cannot be injected.

    C3 requires the C2 Injection receipt, same pool, cap, budget and tokenizer.
    No padding, card truncation, seed retries or C2-text fallback is performed.
    """
    if mode == "fixed":
        from .fixed_length import retrieve_fixed
        return retrieve_fixed(pool, condition, token_budget=token_budget, audit_path=audit_path,
                              counter=counter, max_cards=max_cards, seed=seed, reference=reference,
                              protocol=protocol, tokenizer_binding=tokenizer_binding)
    if mode != "strict" or protocol is not None or tokenizer_binding is not None:
        raise ValueError("Use mode='fixed' for a fixed protocol and tokenizer binding")
    if condition not in ("C0", "C1", "C2", "C3"):
        raise ValueError("Unknown condition")
    integer(token_budget, "token_budget")
    integer(max_cards, "max_cards")
    if condition == "C3":
        integer(seed, "seed")
        if not isinstance(reference, Injection):
            raise ValueError("C3 requires a C2 reference receipt")
    elif seed is not None or reference is not None:
        raise ValueError("seed and reference are only accepted for C3")
    if condition != "C0" and not isinstance(counter, TokenCounter):
        raise ValueError("C1/C2/C3 require an exact TokenCounter; no estimate fallback")
    data = pool.to_dict()
    rows = data["eligible_records"]
    refs = {record_key(ref): ref for ref in data["eligible"]}
    target = None
    if condition == "C3":
        prior = reference.audit
        checks = {"condition": "C2", "pool_id": pool.pool_id,
                  "snapshot_id": data["snapshot_id"], "token_budget": token_budget,
                  "max_cards": max_cards, "tokenizer_id": counter.tokenizer_id,
                  "library_version": LIBRARY_VERSION, "render_version": RENDER_VERSION,
                  "rule_version": RULE_VERSION, "ready": True}
        if any(prior.get(key) != expected for key, expected in checks.items()):
            raise ValueError("C3/C2 pool, snapshot, tokenizer or budget contract differs")
        if counter.count(reference.text) != reference.token_count:
            raise ValueError("C2 text no longer has its recorded exact token count")
        target = reference.token_count
    limit = target if condition == "C3" else token_budget
    if condition == "C0":
        candidates = []
    elif condition == "C3":
        # Hash sorting defines a seeded pseudorandom permutation independent of insertion
        # order, Python hash salt and platform-specific PRNG state. Never uses relevance.
        candidates = sorted(rows, key=lambda row: (
            digest(canonical([RANDOM_VERSION, seed, row["record_id"], row["version"]])),
            record_key(row)))
    else:
        candidates = sorted(
            (row for row in rows if _score(row, data["query"]) > 0
             and (condition != "C1" or row["outcome"] == "success")),
            key=lambda row: (-_score(row, data["query"]), record_key(row)))

    selected, considered = [], []
    selected_count = 0
    if counter is not None:
        counter.count("")
    for row in candidates:
        if len(selected) >= max_cards:
            break
        proposed_count = counter.count(render_cards(selected + [row]))
        fits = proposed_count <= limit
        considered.append({"record_id": row["record_id"], "version": row["version"],
                           "rule_score": None if condition == "C3" else _score(row, data["query"]),
                           "proposed_token_count": proposed_count, "selected": fits})
        if fits:
            selected.append(row)
            selected_count = proposed_count
    candidate_text = render_cards(selected)
    if counter is not None and counter.count(candidate_text) != selected_count:
        raise ValueError("Tokenizer callback is not deterministic for the final fragment")
    matched = selected_count == target if condition == "C3" else None
    ready = matched is not False
    text = candidate_text if ready else ""
    audit = {
        "mode": "strict",
        "library_version": LIBRARY_VERSION, "render_version": RENDER_VERSION,
        "rule_version": RULE_VERSION, "random_version": RANDOM_VERSION,
        "condition": condition, "snapshot_id": data["snapshot_id"], "pool_id": pool.pool_id,
        "query": data["query"], "eligible": data["eligible"], "excluded": data["excluded"],
        "candidate_order": [{"record_id": row["record_id"], "version": row["version"]}
                            for row in candidates],
        "considered": considered, "seed": seed, "token_budget": token_budget,
        "max_cards": max_cards, "tokenizer_id": counter.tokenizer_id if counter else None,
        "count_scope": "entire memory fragment including wrapper; excludes surrounding prompt",
        "count_exact": True, "candidate_token_count": selected_count,
        "token_count": selected_count if ready else 0,
        "token_match": {"target": target, "matched": matched,
                        "reason": "seeded_selection_token_mismatch" if not ready else None},
        "c2_receipt_id": reference.receipt_id if reference else None,
        "candidate_records": [refs[record_key(row)] for row in selected],
        "prepared_records": [refs[record_key(row)] for row in selected] if ready else [],
        "actual_injected": None, "actual_token_count": None,
        "candidate_text": candidate_text, "injection_text": text,
        "injection_sha256": digest(text), "ready": ready,
    }
    result = Injection(canonical(audit), str(Path(audit_path).resolve()))
    _append_audit(result._audit_path, {"event": "prepared", "receipt_id": result.receipt_id,
                                     **result.audit})
    return result


def record_injection(injection: Injection, *, actual_text, request_id):
    """Call at the model-request boundary with the memory fragment actually sent.

    This attests to supplied text, not model uptake or provider billing usage.
    """
    injection.require_ready()
    identifier(request_id, "request_id")
    if actual_text != injection.text:
        raise ValueError("Actual memory fragment differs from the audited preparation")
    audit = injection.audit
    return _append_audit(injection._audit_path, {
        **audit, "event": "injected", "receipt_id": injection.receipt_id,
        "request_id": request_id, "actual_injected": audit["prepared_records"],
        "actual_token_count": injection.token_count,
        "actual_text_sha256": digest(actual_text), "actual_text": actual_text,
    })
