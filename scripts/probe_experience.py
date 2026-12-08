import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from integration.experience import extract_and_store_experience, load_store, prepare_task_experience, save_store
from memory import FrozenError


def main():
    destination = ROOT / "runs" / ("experience-probe-" + uuid.uuid4().hex[:12])
    destination.mkdir()
    store_dir = destination / "store"
    source = ROOT / "runs/integration/09dee66a2f950292dc2b1e00"
    records = extract_and_store_experience(task_id="L1_P47", family="Reduction", task_root=source,
                                          store_dir=store_dir, condition="C2")
    if not records or records[0]["outcome"] != "failure":
        raise RuntimeError("Expected actual pilot static failure evidence")
    for name in ("c2", "c3", "excluded", "heldout"):
        (destination / name).mkdir()
    common = {"task_id": "L1_P48", "order": "wiring-probe", "store_dir": store_dir}
    c2 = prepare_task_experience(condition="C2", task_root=destination / "c2", **common)
    c3 = prepare_task_experience(condition="C3", task_root=destination / "c3",
                                 paired_c2_receipt=destination / "c2/paired-receipt.json", **common)
    if c2.token_count != c3.token_count or c2.audit["pool_id"] != c3.audit["pool_id"]:
        raise RuntimeError("C2/C3 pairing failed")
    excluded = prepare_task_experience(condition="C2", task_id="L1_P47", order="wiring-probe",
                                       store_dir=store_dir, task_root=destination / "excluded")
    if excluded.audit["prepared_records"]:
        raise RuntimeError("Current-task leakage")
    store, before = load_store(store_dir)
    store.freeze()
    save_store(store, store_dir)
    reloaded, frozen = load_store(store_dir)
    try:
        reloaded.add(records[0])
    except FrozenError:
        pass
    else:
        raise RuntimeError("Persisted frozen store was writable")
    if before.snapshot_id != frozen.snapshot_id:
        raise RuntimeError("Freeze changed content")
    result = {"scope": "real pilot failure card plumbing, not transfer experiment",
              "provider_tokenizer_verified": False, "local_tokenizer": "o200k_base",
              "c2_tokens": c2.token_count, "c3_tokens": c3.token_count, "same_pool": True,
              "same_task_excluded": True, "persisted_freeze_enforced": True,
              "directory": str(destination)}
    (destination / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
