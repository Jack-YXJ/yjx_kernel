import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.contract import load_contract, make_plan
from harness.worker import compare_tensors


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_tensor(path):
    import torch
    if not path.is_file() or path.stat().st_size > 64 * 1024 ** 2:
        raise ValueError("Missing or oversized saved tensor")
    return torch.load(path, map_location="cpu", weights_only=True)


def main():
    import torch
    torch.set_num_threads(1)
    rows, errors = [], []
    for manifest_path in sorted((ROOT / "runs/integration").glob("*/manifest.json")):
        metadata = read(manifest_path)["metadata"]
        if not metadata["run_id"].startswith("matrix-v1-"):
            continue
        result_path = manifest_path.parent / "result.json"
        if not result_path.is_file():
            continue
        result = read(result_path)
        if result["status"] != "completed" or not result.get("selected"):
            continue
        selected = result["selected"]
        evidence_path = Path(selected["evaluation"]["harness_evidence"])
        raw = read(evidence_path)
        directory = Path(raw["evidence_directory"])
        row = {"run_id": metadata["run_id"], "checked_pairs": 0, "evidence": str(evidence_path)}
        try:
            if hashlib.sha256(evidence_path.read_bytes()).hexdigest() != selected["evaluation"]["harness_evidence_sha256"]:
                raise ValueError("Evidence hash changed")
            contract = load_contract(directory / "contract.json")
            for repeat in (0, 1):
                plan = make_plan(contract, raw["reference_sha256"], raw["seed"], repeat)
                candidate_name = f"candidate_{repeat}"
                if [case["id"] for case in raw["workers"][candidate_name]["cases"]] != [case["id"] for case in plan]:
                    raise ValueError("Saved case coverage differs from contract plan")
                for case in plan:
                    reference = load_tensor(directory / "eager" / (case["id"] + ".pt"))
                    for worker in (candidate_name, "compile"):
                        compare_tensors(reference, load_tensor(directory / worker / (case["id"] + ".pt")), contract)
                        row["checked_pairs"] += 1
            timing_case = make_plan(contract, raw["reference_sha256"], raw["seed"], 0)[0]
            reference = load_tensor(directory / "eager" / (timing_case["id"] + ".pt"))
            for worker in ("eager", "compile", "candidate_0", "candidate_1"):
                compare_tensors(reference, load_tensor(directory / worker / "post_timing.pt"), contract)
                row["checked_pairs"] += 1
            row["status"] = "saved_outputs_numerically_equal"
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            row.update(status="failed", error=str(error))
            errors.append(row)
        rows.append(row)
    report = {"scope": "CPU numerical recheck of existing artifacts only; no new GPU execution, no independent reviewer",
              "torch_version": torch.__version__, "tasks": rows, "errors": errors}
    output = ROOT / "reviews/matrix-saved-output-recheck.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"tasks": len(rows), "tensor_pairs": sum(row["checked_pairs"] for row in rows), "errors": errors}))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
