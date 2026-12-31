"""Draw what changed and what it cost."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN, PURPLE, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#7b4aa3", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})


def main():
    m = json.loads(Path("results/metrics.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3), width_ratios=[1.05, 1])
    colours = dict(zip(m["after"], (PURPLE, GREEN, BLUE, ORANGE)))
    for beta, v in m["after"].items():
        x, y = [p["perplexity_for_the_base_model"] for p in v["path"]], [p["cheerfulness"] for p in v["path"]]
        a.plot(x, y, marker="o", ms=4, color=colours[beta], lw=1.8, label=f"beta {beta}")
        a.plot(x[-1], y[-1], marker="o", ms=9, color=colours[beta])
    a.plot(m["before"]["perplexity_for_the_base_model"], m["before"]["cheerfulness"], marker="s", ms=8, color="black", ls="", label="before")
    a.set_xscale("log")
    a.set_xticks([5, 10, 100, 1000, 10_000], ["5", "10", "100", "1,000", "10,000"])
    a.set(xlabel="How odd the text looks to the starting model (log scale)", ylabel="Cheerfulness (happy words − sad words)", title="Each dot is a step further in training")
    a.legend(frameon=False, fontsize=9)
    groups = {"stories_with_a_happy_word": "at least one\nhappy word", "stories_with_a_sad_word": "at least one\nsad word", "variety": "variety\nacross stories", "repeated": "repeats itself\nwithin a story"}
    runs = {"before": m["before"], **{f"beta {k}": v for k, v in m["after"].items()}}
    for i, (name, v) in enumerate(runs.items()):
        bars = b.bar([g + (i - 2) * 0.17 for g in range(4)], [100 * v[g] for g in groups], 0.16, color="#444444" if name == "before" else colours[name.split()[1]], label=name)
        b.bar_label(bars, fmt="%.0f", fontsize=7.5, padding=1)
    b.set_xticks(range(4), groups.values(), fontsize=9)
    b.set(ylabel="%", ylim=(0, 118), title="What changed, and what broke")
    b.legend(frameon=False, ncol=5, loc="upper center", fontsize=8, columnspacing=0.9, handlelength=1.2)
    fig.tight_layout()
    fig.savefig("results/scores.png")


if __name__ == "__main__":
    main()
