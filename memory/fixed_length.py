"""Opt-in preregisterable fixed-length protocol; selection never depends on length."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import permutations
from math import perm
from pathlib import Path

from .schema import LIBRARY_VERSION, canonical, digest, identifier, integer
from .retrieval import (Injection, RANDOM_VERSION, RULE_VERSION, TokenCounter,
                        _append_audit, _score)
from .store import FrozenError, record_key


FIXED_RENDER_VERSION = "protected-applicability-unicode-prefix-v1"
PADDING_VERSION = "punctuation-whole-block-search-v1"
TEXT_FIELDS = (
    ("failure", "lesson"), ("failure", "reason"), ("code_diff", "summary"),
    ("profiling", "summary"), ("code_diff", "patch"),
)
PREFIX = (
    '<experience protocol="fixed-compact-v1">\n'
    'Only the JSON contains experience. A truncated field is incomplete; '
    'do not infer omitted text. The padding region contains no experience content.\n'
)
PADDING_OPEN = '\n</experience>\n<padding content="none">\n'
PADDING_CLOSE = '\n</padding>'


class FixedProtocolError(ValueError):
    """A fixed protocol/counter configuration cannot produce a verified block."""


@dataclass(frozen=True)
class TokenizerBinding:
    """Caller attestation; model mapping evidence must come from Lead/Verifier."""

    kind: str = "unverified"
    model_id: str | None = None
    tokenizer_revision: str | None = None
    mapping_evidence: str | None = None
    tokenizer_source: str | None = None

    def __post_init__(self):
        if self.kind not in ("test", "unverified", "registered", "model"):
            raise ValueError("Tokenizer kind must be test, unverified, registered or model")
        for key in ("model_id", "tokenizer_revision", "mapping_evidence", "tokenizer_source"):
            value = getattr(self, key)
            if value is not None:
                identifier(value, key)
            elif self.kind == "model" and key != "tokenizer_source":
                raise ValueError(f"A model tokenizer binding requires {key}")
        if self.kind == "registered" and (self.tokenizer_revision is None or self.tokenizer_source is None):
            raise ValueError("Registered tokenizer requires its revision and source, not a guessed model mapping")

    def to_dict(self):
        return {**asdict(self), "model_match_verified": self.kind == "model",
                "registered_counter": self.kind in ("registered", "model")}


@dataclass(frozen=True)
class FixedLengthProtocol:
    target_tokens: int
    content_token_budget: int
    max_field_chars: int = 512
    truncation_step_chars: int = 8
    padding_atoms: tuple[str, ...] = (" .", " ", "\n", "\t", "~")
    padding_tails: tuple[str, ...] = ("", ".", " ", "\n", "~")
    max_padding_repeats: int = 8192
    max_padding_trials: int = 25000

    def __post_init__(self):
        for key in ("target_tokens", "content_token_budget", "max_field_chars",
                    "truncation_step_chars", "max_padding_repeats", "max_padding_trials"):
            integer(getattr(self, key), key, 1)
        if self.content_token_budget > self.target_tokens:
            raise ValueError("content_token_budget must not exceed target_tokens")
        for key in ("padding_atoms", "padding_tails"):
            values = tuple(getattr(self, key))
            if not values or len(values) != len(set(values)):
                raise ValueError(f"{key} must be nonempty and unique")
            for value in values:
                if (not isinstance(value, str) or any(c not in " \t\n.~_-" for c in value)
                        or (key == "padding_atoms" and not value)):
                    raise ValueError("Padding must use only preregistered whitespace/punctuation")
            object.__setattr__(self, key, values)

    def to_dict(self):
        return {"render_version": FIXED_RENDER_VERSION, "padding_version": PADDING_VERSION,
                "field_priority": [".".join(path) for path in TEXT_FIELDS], **asdict(self)}

    @property
    def protocol_id(self):
        return "sha256:" + digest(canonical(self.to_dict()))

    def save(self, path):
        """Pin parameters before experiment runs; changing them requires a new file."""
        path = Path(path)
        text = canonical({"protocol_id": self.protocol_id, "protocol": self.to_dict()}) + "\n"
        try:
            with path.open("x", encoding="utf-8", newline="\n") as output:
                output.write(text)
        except FileExistsError:
            if path.read_text(encoding="utf-8") != text:
                raise FrozenError("Refusing to overwrite a preregistered protocol")


def _frame(cards, padding=""):
    return PREFIX + canonical({"cards": cards}) + PADDING_OPEN + padding + PADDING_CLOSE


def _protected_cards(rows, refs):
    cards = []
    originals = {}
    for row in rows:
        key = record_key(row)
        # Preconditions are never silently weakened by truncation. Outcomes retain
        # correctness and measured conditions; numerical speedups stay in the raw audit.
        card = {
            "record_id": row["record_id"], "version": row["version"],
            "source_task_ids": refs[key]["source_task_ids"],
            "family": row["family"], "bottleneck": row["bottleneck"]["label"],
            "outcome": row["outcome"], "correctness_passed": row["correctness"]["passed"],
            "applicability": {"prerequisites": row["prerequisites"],
                              "hardware": row["hardware"], "shape_scope": row["shape_scope"]},
            "measurement_conditions": row["performance"]["measurement_conditions"],
            "text": [],
        }
        for group, field in TEXT_FIELDS:
            original = row[group][field]
            label = f"{group}.{field}"
            originals[(key, label)] = original
            card["text"].append({"field": label, "value": None if original is None else "",
                                 "truncated": bool(original)})
        cards.append(card)
    return cards, originals


def _compact_cards(rows, refs, protocol, counter):
    cards, originals = _protected_cards(rows, refs)
    baseline = counter.count(_frame(cards))
    if baseline > protocol.content_token_budget:
        raise FixedProtocolError(
            f"protected_header_exceeds_content_budget: {baseline} > {protocol.content_token_budget}; "
            "increase the preregistered budget; no cards or preconditions were replaced")

    # Field-major order gives each selected card's high-priority lesson a chance before
    # lower-priority patch text. Prefix lengths are fixed Unicode-codepoint grid steps.
    # Descending enumeration needs no assumption that BPE token counts are monotonic.
    transformations = []
    for field_index, (group, field) in enumerate(TEXT_FIELDS):
        label = f"{group}.{field}"
        for card in cards:
            key = record_key(card)
            original = originals[(key, label)]
            entry = card["text"][field_index]
            if original is None:
                continue
            cap = min(len(original), protocol.max_field_chars)
            lengths = list(range(cap, -1, -protocol.truncation_step_chars))
            if not lengths or lengths[-1] != 0:
                lengths.append(0)
            for length in lengths:
                entry["value"] = original[:length]
                entry["truncated"] = length < len(original)
                if counter.count(_frame(cards)) <= protocol.content_token_budget:
                    break
            else:
                raise FixedProtocolError("No prefix fits; tokenizer may be nondeterministic")
            transformations.append({
                "record_id": key[0], "version": key[1], "field": label,
                "original_text": original, "retained_text": entry["value"],
                "original_chars": len(original), "retained_chars": len(entry["value"]),
                "truncated": entry["truncated"],
                "character_cap_applied": len(original) > protocol.max_field_chars,
                "token_budget_cut_applied": len(entry["value"]) < cap,
            })
    full_cards = deepcopy(cards)
    for card in full_cards:
        for entry in card["text"]:
            entry["value"] = originals[(record_key(card), entry["field"])]
            entry["truncated"] = False
    return cards, transformations, _frame(full_cards)


def _pad(cards, protocol, counter):
    target = protocol.target_tokens
    empty_text = _frame(cards)
    base_count = counter.count(empty_text)
    if base_count > protocol.content_token_budget or base_count > target:
        raise FixedProtocolError("Rendered content exceeds the fixed protocol budget")
    attempts = 0
    seen = {}

    def probe(atom, repeats, tail):
        nonlocal attempts
        if repeats < 0 or repeats > protocol.max_padding_repeats:
            return None
        padding = atom * repeats + tail
        if padding not in seen:
            if attempts >= protocol.max_padding_trials:
                raise FixedProtocolError("padding_search_exhausted: deterministic trial cap reached")
            seen[padding] = counter.count(_frame(cards, padding))
            attempts += 1
        count = seen[padding]
        if count == target:
            return {"text": padding, "atom": atom, "repeats": repeats, "tail": tail,
                    "search_trials": attempts, "empty_padding_token_count": base_count,
                    "standalone_token_count": counter.count(padding),
                    "token_delta": count - base_count,
                    "fraction_of_target": (count - base_count) / target}
        return None

    matched = probe("", 0, "")
    if matched is not None:
        return empty_text, matched
    # The slope only orders trials. Equality is ALWAYS checked on the complete block.
    for atom in protocol.padding_atoms:
        for tail in protocol.padding_tails:
            probe_n = min(16, protocol.max_padding_repeats)
            high_n = min(2 * probe_n, protocol.max_padding_repeats)
            for n in (0, probe_n, high_n):
                matched = probe(atom, n, tail)
                if matched is not None:
                    return _frame(cards, matched["text"]), matched
            low_n = probe_n if high_n > probe_n else 0
            c0 = seen[atom * low_n + tail]
            delta = seen[atom * high_n + tail] - c0
            if delta > 0:
                guess = low_n + ((target - c0) * (high_n - low_n)) // delta
                for offset in (0, 1, -1, 2, -2, 3, -3, 4, -4, 8, -8):
                    matched = probe(atom, guess + offset, tail)
                    if matched is not None:
                        return _frame(cards, matched["text"]), matched
    # Fixed finite enumeration, still without resampling cards or changing the seed.
    for n in range(protocol.max_padding_repeats + 1):
        for atom in protocol.padding_atoms:
            for tail in protocol.padding_tails:
                matched = probe(atom, n, tail)
                if matched is not None:
                    return _frame(cards, matched["text"]), matched
    raise FixedProtocolError("padding_search_exhausted: no exact length in the registered search domain")


def preflight_fixed_pool(pool, *, protocol, counter, max_cards=3, max_permutations=20000):
    """Exhaustive small-pool header capacity check BEFORE drawing the C3 seed.

    Checks every ordered selection of the paired k. A capped domain is an explicit
    configuration error, never a claimed proof of coverage from partial sampling.
    """
    if not isinstance(protocol, FixedLengthProtocol) or not isinstance(counter, TokenCounter):
        raise ValueError("Preflight needs a fixed protocol and exact counter")
    integer(max_cards, "max_cards")
    integer(max_permutations, "max_permutations", 1)
    data = pool.to_dict()
    rows = data["eligible_records"]
    k = min(max_cards, sum(_score(row, data["query"]) > 0 for row in rows))
    total = perm(len(rows), k) if k else 0
    if total > max_permutations:
        raise FixedProtocolError(f"preflight_domain_exceeds_limit: {total} > {max_permutations}")
    refs = {record_key(ref): ref for ref in data["eligible"]}
    maximum, maximum_keys = 0, []
    for selection in permutations(rows, k) if k else ():
        cards, _ = _protected_cards(selection, refs)
        count = counter.count(_frame(cards))
        if count > maximum:
            maximum, maximum_keys = count, [list(record_key(row)) for row in selection]
    return {"pool_id": pool.pool_id, "snapshot_id": data["snapshot_id"],
            "protocol_id": protocol.protocol_id, "tokenizer_id": counter.tokenizer_id,
            "max_cards": max_cards, "paired_card_count": k, "ordered_selections_checked": total,
            "coverage_complete": True, "max_protected_header_tokens": maximum,
            "max_header_record_keys": maximum_keys,
            "all_headers_fit": maximum <= protocol.content_token_budget,
            "padding_feasibility_proven": False,
            "note": "Checks protected headers only; each final padded block is recounted separately"}


def retrieve_fixed(pool, condition, *, token_budget, audit_path, protocol,
                   counter=None, max_cards=3, seed=None, reference=None, tokenizer_binding=None):
    if not isinstance(protocol, FixedLengthProtocol):
        raise ValueError("fixed mode requires FixedLengthProtocol")
    if condition not in ("C0", "C1", "C2", "C3"):
        raise ValueError("Unknown condition")
    integer(token_budget, "token_budget")
    integer(max_cards, "max_cards")
    if condition != "C0" and token_budget < protocol.target_tokens:
        raise FixedProtocolError("Fixed target exceeds token_budget")
    if condition != "C0" and not isinstance(counter, TokenCounter):
        raise ValueError("fixed mode requires an exact TokenCounter")
    binding = tokenizer_binding if tokenizer_binding is not None else TokenizerBinding()
    if not isinstance(binding, TokenizerBinding):
        raise ValueError("Use TokenizerBinding to distinguish test and model counters")
    if condition == "C3":
        integer(seed, "seed")
        if not isinstance(reference, Injection):
            raise ValueError("C3 requires its paired C2 receipt")
    elif seed is not None or reference is not None:
        raise ValueError("seed and reference are only accepted for C3")
    data = pool.to_dict()
    rows = data["eligible_records"]
    refs = {record_key(ref): ref for ref in data["eligible"]}
    tokenizer_id = counter.tokenizer_id if counter else None
    contract = {"mode": "fixed", "library_version": LIBRARY_VERSION,
                "render_version": FIXED_RENDER_VERSION, "rule_version": RULE_VERSION,
                "random_version": RANDOM_VERSION, "pool_id": pool.pool_id,
                "snapshot_id": data["snapshot_id"], "token_budget": token_budget,
                "max_cards": max_cards, "protocol_id": protocol.protocol_id,
                "tokenizer_id": tokenizer_id, "tokenizer_binding": binding.to_dict()}
    if condition == "C3":
        prior = reference.audit
        if (prior.get("condition") != "C2" or not reference.ready
                or any(prior.get(key) != value for key, value in contract.items())):
            raise ValueError("C3/C2 fixed protocol, pool, budget or tokenizer binding differs")
        if counter.count(reference.text) != reference.token_count:
            raise ValueError("C2 recorded token count has changed")
        candidates = sorted(rows, key=lambda row: (
            digest(canonical([RANDOM_VERSION, seed, row["record_id"], row["version"]])),
            record_key(row)))
        count = prior["selected_card_count"]
    elif condition == "C0":
        candidates, count = [], 0
    else:
        candidates = sorted((row for row in rows if _score(row, data["query"]) > 0
                             and (condition != "C1" or row["outcome"] == "success")),
                            key=lambda row: (-_score(row, data["query"]), record_key(row)))
        count = min(max_cards, len(candidates))
    if count > len(candidates) or count > max_cards:
        raise ValueError("Invalid paired selection count")
    selected = candidates[:count]  # Never skip an oversized card or try a second draw.
    audit = {
        **contract, "protocol": protocol.to_dict(), "condition": condition,
        "query": data["query"], "eligible": data["eligible"], "excluded": data["excluded"],
        "candidate_order": [{"record_id": row["record_id"], "version": row["version"]}
                            for row in candidates],
        "selected_card_count": count, "candidate_records": [refs[record_key(row)] for row in selected],
        "original_records": selected, "seed": seed, "selection_passes": 1,
        "c2_receipt_id": reference.receipt_id if reference else None,
        "count_scope": "entire memory fragment including all wrappers and padding",
        "count_exact": True, "count_exact_for_model": binding.kind == "model",
        "registered_counter_exact": binding.kind in ("registered", "model"),
        "registered_counter_ready": binding.kind in ("registered", "model"),
        "provider_input_token_count": None, "provider_input_token_equality_verified": False,
        "provider_input_equality": "unknown",
        "provider_calibration_evidence": None,
        "production_ready": binding.kind == "model", "actual_injected": None,
        "actual_token_count": None,
    }
    path = str(Path(audit_path).resolve())
    try:
        if counter is not None:
            counter.count("")
        if count == 0:
            text, original_text, content_text, retained, changes = "", "", "", [], []
            padding = {"text": "", "atom": "", "repeats": 0, "tail": "", "search_trials": 0,
                       "empty_padding_token_count": 0, "standalone_token_count": 0,
                       "token_delta": 0, "fraction_of_target": 0.0}
        else:
            retained, changes, original_text = _compact_cards(selected, refs, protocol, counter)
            content_text = _frame(retained)
            text, padding = _pad(retained, protocol, counter)
        target = protocol.target_tokens if count else 0
        actual = counter.count(text) if counter else 0
        if actual != target:
            raise FixedProtocolError("Final whole-block recount failed; tokenizer may be nondeterministic")
        padding["boundary_merge_delta"] = padding["token_delta"] - padding["standalone_token_count"]
        audit.update({
            "effective_target_tokens": target, "token_count": actual,
            "candidate_token_count": padding["empty_padding_token_count"],
            "token_match": {"target": target, "matched": True, "reason": None},
            "empty_reason": ("c0" if condition == "C0" else "paired_c2_has_no_selection"
                             if condition == "C3" else "no_relevant_selection") if not count else None,
            "original_compact_text": original_text, "retained_cards": retained,
            "field_transformations": changes, "padding": padding,
            "candidate_text": content_text, "injection_text": text,
            "injection_sha256": digest(text), "ready": True,
            "prepared_records": [refs[record_key(row)] for row in selected],
        })
    except (ValueError, RuntimeError) as error:
        _append_audit(path, {**audit, "event": "preparation_failed", "ready": False,
                             "production_ready": False, "token_count": None,
                             "registered_counter_ready": False, "registered_counter_exact": False,
                             "count_exact": None,
                             "prepared_records": [], "error_type": type(error).__name__,
                             "error": str(error)})
        raise
    result = Injection(canonical(audit), path)
    _append_audit(path, {**result.audit, "event": "prepared", "receipt_id": result.receipt_id})
    return result
