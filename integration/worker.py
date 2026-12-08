"""Trusted controller process; candidate code runs only inside harness OS workers."""
import argparse
import json
from pathlib import Path

from .common import digest, read_json, write_json
from .evaluation import adapt_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    request = read_json(parser.parse_args().request)
    from harness.evaluate import evaluate
    from harness.contract import canonical_hash, load_contract
    directory = Path(request["directory"])
    output = directory / "harness.json"
    kwargs = {"reference": directory / "reference.py", "output": output,
              "device": request["device"], "seed": request["seed"],
              "config": Path(request["config"]), "metadata": request["metadata"],
              "review": request.get("review")}
    if request["kind"] == "reference-anchor":
        kwargs["kind"] = "reference-anchor"
    else:
        kwargs["candidate"] = directory / "kernel.py"
    raw = evaluate(**kwargs)
    result = adapt_result(raw, source_sha256=digest((directory / "kernel.py").read_bytes()),
                          evidence_file=output, contract_sha256=canonical_hash(load_contract(request["config"])))
    if raw.get("reference_sha256") != digest((directory / "reference.py").read_bytes()):
        raise RuntimeError("Reference identity mismatch")
    write_json(directory / "adapted.json", result)
    print("[test_kernel] RESULT_JSON=" + json.dumps(result, allow_nan=False))
    anchor_ok = result["kind"] == "reference-anchor" and result["correct"] and result["reference_valid"]
    speed = (result.get("speedup") or {}).get("eager")
    performance_ok = type(speed) in (int, float) and speed > 1.0
    raise SystemExit(0 if anchor_ok or ((result["all_pass"] or result.get("inner_pass")) and performance_ok) else 1)


if __name__ == "__main__":
    main()
