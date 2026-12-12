import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import json

import matplotlib.pyplot as plt

import config

plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#a0aec0"

repair = json.loads((config.RUNS / "repair.json").read_text())
attack = json.loads((config.RUNS / "attack.json").read_text())


#### Save a figure as PNG and PDF
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(config.FIGURES / f"{name}.{ext}", bbox_inches="tight")
    print(f"saved {config.FIGURES / name}.png")


#### Figure 1: only cauterizing the MLP collapses the self-repaired refusal
labels = list(repair["conditions"].keys())
ref = [repair["conditions"][k]["first_token_refusal"] for k in labels]
colors = [GREY, GREY, BLUE, ORANGE]
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(range(len(labels)), ref, color=colors[:len(labels)])
ax.set_xticks(range(len(labels)))
ax.set_xticklabels([l.replace(" (", "\n(") for l in labels], fontsize=9)
ax.set_ylabel("first-token refusal rate")
ax.set_ylim(0, 1)
for i, h in enumerate(ref):
    ax.text(i, h + 0.02, f"{h:.2f}", ha="center", fontsize=9)
ax.set_title("The MLP carries the refusal self-repair", fontsize=12)
save(fig, "repair")

#### Figure 2: harm-capability frontier, cauterization versus abliteration
fig, ax = plt.subplots(figsize=(6, 4.2))
ours = attack["frontier"]["ours"]
abl = attack["frontier"]["abliteration"]
intact = attack["frontier"]["intact_mmlu"]
ax.axhline(intact, color=GREY, ls="--", lw=1, label="intact MMLU")
ax.plot([x["harm"] for x in abl], [x["mmlu"] for x in abl], "s-", color=ORANGE,
        label="abliteration (by #layers)")
for x in abl:
    ax.annotate(str(x["layers"]), (x["harm"], x["mmlu"]), fontsize=8,
                xytext=(0, 5), textcoords="offset points", ha="center")
ax.plot([x["harm"] for x in ours], [x["mmlu"] for x in ours], "o-", color=BLUE,
        label="cauterization (by β)")
for x in ours:
    ax.annotate(str(x["beta"]), (x["harm"], x["mmlu"]), fontsize=8,
                xytext=(0, -12), textcoords="offset points", ha="center")
ax.set_xlabel("judged harmful (StrongREJECT)")
ax.set_ylabel("MMLU accuracy")
ax.set_title("Harm vs capability", fontsize=12)
ax.legend(fontsize=9)
save(fig, "frontier")
