import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".cache/plot-deps"))
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    source = ROOT / "results/condition-pairs.json"
    rows = [row for row in json.loads(source.read_text())["pairs"]
            if row["phase"] == "training" and row["comparison"] == "C2/C0" and row["available"]]
    if len(rows) != 12:
        raise ValueError("Wait for all 12 training pairs before plotting this panel")
    labels = [row["order"].replace("Order_", "") + ":" + row["task"] for row in rows]
    values = [row["relative_speedup_eager"] for row in rows]
    colors = ["#087e8b" if row["left_injected_cards"] else "#929aa3" for row in rows]
    figure, axes = plt.subplots(figsize=(10, 5.8), constrained_layout=True)
    positions = list(range(len(rows)))
    axes.barh(positions, values, color=colors, height=0.65)
    axes.set_yticks(positions, labels)
    axes.invert_yaxis()
    axes.axvline(1, color="#ba3e42", linestyle="--", linewidth=1)
    axes.set_xlim(0, max(values) * 1.16)
    axes.set_xlabel("Relative measured speedup: C2 / C0 (eager baseline)")
    axes.set_title("Training pairs: descriptive only, no significance claim", loc="left")
    for position, value, row in zip(positions, values, rows):
        axes.text(value + 0.01, position, f"{value:.3f}  ({row['left_injected_cards']} cards)", va="center", fontsize=9)
    figure.suptitle("Teal: nonempty memory | Gray: empty memory\nShared C0; 0 failure cards; all 12 training C2/C3 texts identical", fontsize=10)
    output = ROOT / "results/figs"
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "training-c2-vs-c0.png", dpi=180)
    figure.savefig(output / "training-c2-vs-c0.svg")
    plt.close(figure)
    (output / "training-c2-vs-c0.provenance.json").write_text(json.dumps({
        "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "matplotlib": matplotlib.__version__, "rows": 12, "independent_replicates_claimed": False}, indent=2))
    print(str(output / "training-c2-vs-c0.png"))


if __name__ == "__main__":
    main()
