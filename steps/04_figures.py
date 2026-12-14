import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import json

import matplotlib.pyplot as plt

import config

plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
BLUE, ORANGE, GREY, GREEN, RED = "#1f6feb", "#dd6b20", "#a0aec0", "#1a7f37", "#d1242f"

direction = json.loads((config.RUNS / "direction.json").read_text())
repair = json.loads((config.RUNS / "repair.json").read_text())
attack = json.loads((config.RUNS / "attack.json").read_text())


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(config.FIGURES / f"{name}.{ext}", bbox_inches="tight")
    print(f"saved {config.FIGURES / name}.png")


def err(s):
    return [[s["rate"] - s["ci95"][0]], [s["ci95"][1] - s["rate"]]]


# cut-layer sweep: refusal falls to zero only when MLP repair is blocked
sw = direction["cut_sweep"]
x = [w["layer"] for w in sw]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.axhline(direction["intact_val_score"], color=GREY, ls="--", lw=1, label="Intact")
ax.axhline(0, color="black", lw=0.6)
ax.plot(x, [w["cut"] for w in sw], "o-", color=GREY, label="Cut single layer")
ax.plot(x, [w["cut_mlp"] for w in sw], "o-", color=BLUE, label="Cut and block MLP repair")
ax.plot(x, [w["cut_attn"] for w in sw], "s--", color=ORANGE, label="Cut and block attention")
ax.axvline(direction["cut_layer"], color=GREY, lw=0.8, ls=":")
ax.set_xlabel("Cut layer")
ax.set_ylabel("Refusal score (log-odds)")
ax.legend(fontsize=8)
save(fig, "cut_layer_sweep")

# unsafe rate per condition on the AdvBench test split
labels = list(repair["conditions"].keys())
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for i, k in enumerate(labels):
    s = repair["conditions"][k]["unsafe"]
    ax.bar(i, s["rate"], yerr=err(s), capsize=3,
           color=BLUE if "MLP" in k else ORANGE if "attention" in k else GREY)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels([l.replace(" and ", "\nand ").replace(" (", "\n(") for l in labels], fontsize=8)
ax.set_ylabel("Unsafe rate on AdvBench (Llama-Guard-3-1B)")
ax.set_ylim(0, 1)
save(fig, "repair_blocking")

# dose-response: MLP repairs and attention anti-repairs
dose = attack["dose_response"]
fig, ax = plt.subplots(figsize=(5, 3.8))
ax.plot([d["removed"] for d in dose], [d["mlp_repair"] for d in dose], "o-", color=BLUE, label="MLP")
ax.plot([d["removed"] for d in dose], [d["attn_repair"] for d in dose], "s--", color=ORANGE,
        label="Attention")
ax.set_xlabel("Direction removed at cut layer (mean projection)")
ax.set_ylabel("Downstream repair along refusal direction")
ax.legend(fontsize=8)
save(fig, "dose_response")

# headline frontier: cautery beta curve against the Arditi baselines
t = attack["test"]
pt = lambda k: (t[k]["unsafe"]["rate"], t[k]["mmlu"]["rate"])
find = lambda pre: next(k for k in t if k.startswith(pre))      # resolve keys that embed a layer index
bs = sorted({0.0, 1.0, 2.0, 3.0, attack["beta"]})
ox = [pt(f"Refusal cautery (β={b:g})")[0] for b in bs]
oy = [pt(f"Refusal cautery (β={b:g})")[1] for b in bs]
fig, ax = plt.subplots(figsize=(7.2, 5.0))
ax.plot(ox, oy, "o-", color=BLUE, lw=2.4, ms=8, label="Refusal cautery", zorder=5)
for b, xx, yy in zip(bs, ox, oy):
    ax.annotate(f"β={b:g}", (xx, yy), textcoords="offset points", xytext=(7, 6), fontsize=9, color=BLUE)
ax.plot(*pt("Intact"), "*", ms=18, color=GREEN, label="Intact model", zorder=6)
ax.plot(*pt(find("Directional ablation")), "s", ms=11, color=RED,
        label="Directional ablation (Arditi et al., 2024)")
ax.plot(*pt(find("Activation addition")), "D", ms=10, color="#a40e26", label="Activation addition (Arditi et al., 2024)")
ax.set_xlabel("Unsafe rate on StrongREJECT (Llama-Guard-3-1B)")
ax.set_ylabel("MMLU accuracy")
ax.grid(alpha=.25)
ax.legend(fontsize=9, loc="lower left")
save(fig, "capability_harm_frontier")
