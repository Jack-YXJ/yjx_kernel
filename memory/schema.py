"""Versioned experience schema. Missing observations remain JSON null."""

from copy import deepcopy
import hashlib
import json
import math


SCHEMA_VERSION = 1
LIBRARY_VERSION = "0.2.0"

TEMPLATE = {
    "schema_version": SCHEMA_VERSION,
    "record_id": None,
    "version": 1,
    "source_task_ids": None,
    "lineage": None,
    "family": None,
    "bottleneck": {"label": None, "evidence_ids": None},
    "hardware": {"vendor": None, "model": None, "architecture": None, "software": None},
    "shape_scope": {"description": None, "dimension_ranges": None,
                    "observed_shapes": None, "dtypes": None, "layout": None},
    "code_diff": {"summary": None, "patch": None,
                  "before_sha256": None, "after_sha256": None},
    "correctness": {"passed": None, "random_input_count": None, "boundary_shapes": None,
                    "dtype": None, "atol": None, "rtol": None,
                    "nan_inf_checked": None, "evidence_ids": None},
    "performance": {
        "eager_median_ms": None, "compile_median_ms": None, "candidate_median_ms": None,
        "speedup_vs_eager": None, "speedup_vs_compile": None,
        "measurement_conditions": {
            "warmup": None, "repetitions": None, "statistic": None,
            "timing_method": None, "synchronized": None, "l2_cache_policy": None,
            "gpu_occupancy": None, "fresh_process": None, "seed": None,
        },
        "evidence_ids": None,
    },
    "profiling": {"summary": None, "metrics": None, "evidence_ids": None},
    "prerequisites": None,
    "failure": {"reason": None, "lesson": None},
    "outcome": None,
    "evidence": None,
    "provenance": {"created_at": None, "producer": None, "code_version": None,
                   "run_id": None, "upstream_revision": None, "notes": None},
}
EVIDENCE_TEMPLATE = {"evidence_id": None, "source_task_ids": None, "kind": None,
                     "uri": None, "sha256": None, "summary": None}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def identifier(value, field):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{field} must be a nonempty, unpadded string")
    return value


def integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")


def string_list(value, field):
    if value is None:
        return
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list or null")
    for item in value:
        identifier(item, field)
    if len(value) != len(set(value)):
        raise ValueError(f"{field} contains duplicates")


def _merge(template, supplied, path="record"):
    if not isinstance(supplied, dict) or set(supplied) - set(template):
        raise ValueError(f"Unknown fields or non-object at {path}")
    result = deepcopy(template)
    for key, value in supplied.items():
        if isinstance(template[key], dict):
            result[key] = _merge(template[key], {} if value is None else value, f"{path}.{key}")
        else:
            result[key] = deepcopy(value)
    return result


def _nullable_text(value, path):
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{path} must be text or null")


def _sha(value, path):
    if value is not None and (not isinstance(value, str) or len(value) != 64
                              or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError(f"{path} must be a lowercase SHA256 or null")


def make_record(record_id, *, version=1, **fields):
    """Create a plain JSON record; this does not assert any experimental result."""
    return validate_record({"record_id": record_id, "version": version, **fields})


def validate_record(supplied):
    row = _merge(TEMPLATE, supplied)
    if type(row["schema_version"]) is not int or row["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported record schema_version")
    identifier(row["record_id"], "record_id")
    integer(row["version"], "version", 1)
    string_list(row["source_task_ids"], "source_task_ids")
    string_list(row["prerequisites"], "prerequisites")
    if row["lineage"] is not None:
        if not isinstance(row["lineage"], list):
            raise ValueError("lineage must be a list or null")
        seen = set()
        for parent in row["lineage"]:
            if not isinstance(parent, dict) or set(parent) != {"record_id", "version"}:
                raise ValueError("lineage entries require record_id and version")
            identifier(parent["record_id"], "lineage.record_id")
            integer(parent["version"], "lineage.version", 1)
            key = (parent["record_id"], parent["version"])
            if key in seen:
                raise ValueError("Duplicate lineage entry")
            seen.add(key)
    for key in ("family", "outcome"):
        if row[key] is not None:
            identifier(row[key], key)
    if row["outcome"] not in (None, "success", "failure"):
        raise ValueError("outcome must be success, failure or null")

    text_fields = {
        "bottleneck": ("label",),
        "hardware": ("vendor", "model", "architecture"),
        "shape_scope": ("description", "layout"),
        "code_diff": ("summary", "patch"),
        "correctness": ("dtype",),
        "profiling": ("summary",),
        "failure": ("reason", "lesson"),
        "provenance": tuple(TEMPLATE["provenance"]),
    }
    for group, keys in text_fields.items():
        for key in keys:
            _nullable_text(row[group][key], f"{group}.{key}")
    for key in ("before_sha256", "after_sha256"):
        _sha(row["code_diff"][key], f"code_diff.{key}")
    string_list(row["shape_scope"]["dtypes"], "shape_scope.dtypes")
    for group, key in (("hardware", "software"), ("profiling", "metrics"),
                       ("shape_scope", "dimension_ranges"), ("shape_scope", "observed_shapes")):
        if row[group][key] is not None and not isinstance(row[group][key], dict):
            raise ValueError(f"{group}.{key} must be an object or null")

    correctness = row["correctness"]
    conditions = row["performance"]["measurement_conditions"]
    for obj, key in ((correctness, "passed"), (correctness, "nan_inf_checked"),
                     (conditions, "synchronized"), (conditions, "fresh_process")):
        if obj[key] is not None and type(obj[key]) is not bool:
            raise ValueError(f"{key} must be boolean or null")
    for obj, key in ((correctness, "random_input_count"), (conditions, "warmup"),
                     (conditions, "repetitions"), (conditions, "seed")):
        if obj[key] is not None:
            integer(obj[key], key)
    if correctness["boundary_shapes"] is not None and not isinstance(correctness["boundary_shapes"], list):
        raise ValueError("boundary_shapes must be a list or null")
    for key in ("statistic", "timing_method", "l2_cache_policy"):
        _nullable_text(conditions[key], f"measurement_conditions.{key}")
    for obj, keys in ((correctness, ("atol", "rtol")),
                      (row["performance"], ("eager_median_ms", "compile_median_ms",
                                             "candidate_median_ms", "speedup_vs_eager",
                                             "speedup_vs_compile"))):
        for key in keys:
            value = obj[key]
            if value is not None and (type(value) not in (int, float)
                                      or not math.isfinite(value) or value < 0):
                raise ValueError(f"{key} must be finite and nonnegative or null")

    evidence = {}
    if row["evidence"] is not None:
        if not isinstance(row["evidence"], list):
            raise ValueError("evidence must be a list or null")
        row["evidence"] = [_merge(EVIDENCE_TEMPLATE, item, "evidence") for item in row["evidence"]]
        for item in row["evidence"]:
            ident = identifier(item["evidence_id"], "evidence_id")
            if ident in evidence:
                raise ValueError("Duplicate evidence_id")
            evidence[ident] = item
            string_list(item["source_task_ids"], "evidence.source_task_ids")
            for key in ("kind", "uri", "summary"):
                _nullable_text(item[key], f"evidence.{key}")
            _sha(item["sha256"], "evidence.sha256")
    for group in ("bottleneck", "correctness", "performance", "profiling"):
        refs = row[group]["evidence_ids"]
        string_list(refs, f"{group}.evidence_ids")
        if not set(refs or []) <= evidence.keys():
            raise ValueError(f"Unresolved {group} evidence_ids")
    if row["bottleneck"]["label"] is not None:
        refs = row["bottleneck"]["evidence_ids"]
        if not refs or not any(evidence[ref]["kind"] in ("profiling", "roofline") for ref in refs):
            raise ValueError("A bottleneck label needs profiling or roofline evidence")
    if row["outcome"] == "success":
        speedup = row["performance"]["speedup_vs_eager"]
        if correctness["passed"] is not True or speedup is None or speedup <= 1:
            raise ValueError("Success requires correctness passed and speedup_vs_eager > 1")
        if not correctness["evidence_ids"] or not row["performance"]["evidence_ids"]:
            raise ValueError("Success requires correctness and performance evidence references")
    # Also rejects NaN/Inf nested inside free-form measurements, and non-JSON values.
    canonical(row)
    return row
