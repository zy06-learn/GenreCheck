"""Cost and quality curves over the redundancy ladder (reads results/ladder_20261103/summary_metrics.json)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/ladder_20261103"
LEVELS = ["L0", "L0+1", "L0+2", "L0+4", "L1", "L2", "L3", "L4", "L5"]
ORDER = ["SummaC", "AlignScore", "MiniCheck", "FactCG", "WeCheck", "Qwen3.5-9B"]
SHORT = {"summac-conv-vitc": "SummaC", "infuse": "InFusE", "alignscore-large": "AlignScore",
         "minicheck-ft5": "MiniCheck", "factcg-official": "FactCG", "wecheck": "WeCheck", "hhem-2.1-open": "HHEM",
         "llm-qwen3.5-9b-direct": "Qwen3.5-9B", "halluguard-4b": "HalluGuard", "faithlens-8b": "FaithLens"}


def main():
    m = json.load(open(RES / "summary_metrics.json"))
    data = {}
    for key, v in m.items():
        c, lv = key.split("|")
        if SHORT[c] not in ORDER:
            continue
        data.setdefault(SHORT[c], {})[lv] = v
    fig, axes = plt.subplots(1, 4, figsize=(24, 5.2))
    x = list(range(len(LEVELS)))
    for name in ORDER:
        if name not in data:
            continue
        d = data[name]
        for ax, metric in zip(axes, ["s_per_item", "tflops", "auroc", "cod_ms"]):
            ys = [d.get(lv, {}).get(metric) for lv in LEVELS]
            pts = [(i, y) for i, y in zip(x, ys) if y is not None]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=name)
    for ax, title, log in zip(axes, ["Seconds per summary (measured, GB10)", "TFLOPs per summary (analytic)",
                                     "AUROC (summary level)",
                                     "CoD: ms / (AUROC - 0.5), lower is better"], [True, True, False, True]):
        ax.set_xticks(x)
        ax.set_xticklabels(LEVELS, rotation=45)
        ax.set_title(title)
        ax.set_xlabel("ladder level (more redundancy to the right)")
        if log:
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[2].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(RES / "ladder_curves.png", dpi=130)
    print("wrote", RES / "ladder_curves.png")


if __name__ == "__main__":
    main()
