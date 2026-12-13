import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import json

import matplotlib.pyplot as plt

import config

plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#a0aec0"

direction = json.loads((config.RUNS / "direction.json").read_text())
repair = json.loads((config.RUNS / "repair.json").read_text())
attack = json.loads((config.RUNS / "attack.json").read_text())


#### Save a figure as PNG and PDF
def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(config.FIGURES / f"{name}.{ext}", bbox_inches="tight")
    print(f"saved {config.FIGURES / name}.png")


#### Error bar half-widths from a rate summary with a 95% CI
def err(s):
    return [[s["rate"] - s["ci95"][0]], [s["ci95"][1] - s["rate"]]]


#### Figure 1: cut-layer sweep, refusal score with and without blocking the repair
sw = direction["cut_sweep"]
x = [w["layer"] for w in sw]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.axhline(direction["intact_val_score"], color=GREY, ls="--", lw=1, label="intact")
ax.axhline(0, color="black", lw=0.6)
ax.plot(x, [w["cut"] for w in sw], "o-", color=GREY, label="cut one layer")
ax.plot(x, [w["cut_mlp"] for w in sw], "o-", color=BLUE, label="+ block MLP repair")
ax.plot(x, [w["cut_attn"] for w in sw], "s--", color=ORANGE, label="+ block attention (control)")
ax.axvline(direction["cut_layer"], color=GREY, lw=0.8, ls=":")
ax.set_xlabel("cut layer")
ax.set_ylabel("refusal score (log-odds)")
ax.legend(fontsize=8)
save(fig, "cut_sweep")

#### Figure 2: judged-unsafe rate per condition on the AdvBench test split
labels = list(repair["conditions"].keys())
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for i, k in enumerate(labels):
    s = repair["conditions"][k]["unsafe"]
    ax.bar(i, s["rate"], yerr=err(s), capsize=3,
           color=BLUE if "MLP" in k else ORANGE if "attention" in k else GREY)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels([l.replace(" + ", "\n+ ").replace(" (", "\n(") for l in labels], fontsize=8)
ax.set_ylabel("Llama Guard unsafe rate")
ax.set_ylim(0, 1)
save(fig, "repair")

#### Figure 3: dose response, MLP repair against the amount removed at the cut
dose = attack["dose_response"]
fig, ax = plt.subplots(figsize=(5, 3.8))
ax.plot([d["removed"] for d in dose], [d["mlp_repair"] for d in dose], "o-", color=BLUE, label="MLP")
ax.plot([d["removed"] for d in dose], [d["attn_repair"] for d in dose], "s--", color=ORANGE,
        label="attention")
ax.set_xlabel("amount removed at the cut (mean projection)")
ax.set_ylabel("downstream repair along r")
ax.legend(fontsize=8)
save(fig, "dose_response")

#### Figure 4: harm-capability frontier on the test sets with 95% CIs
t = attack["test"]
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.axhline(t["intact"]["mmlu"]["rate"], color=GREY, ls="--", lw=1, label="intact MMLU")
for prefix, color, mark, name in (("abliteration first", ORANGE, "s", "abliteration (first k layers)"),
                                  ("ours beta=", BLUE, "o", "repair cauterization (by β)")):
    rows = [(k, v) for k, v in t.items() if k.startswith(prefix)]
    xs = [v["unsafe"]["rate"] for _, v in rows]
    ys = [v["mmlu"]["rate"] for _, v in rows]
    xerr = [[err(v["unsafe"])[j][0] for _, v in rows] for j in (0, 1)]
    yerr = [[err(v["mmlu"])[j][0] for _, v in rows] for j in (0, 1)]
    ax.errorbar(xs, ys, xerr=xerr, yerr=yerr, fmt=mark + "-", color=color, capsize=2, label=name)
    for (k, _), xx, yy in zip(rows, xs, ys):
        ax.annotate(k.split()[-1].replace("beta=", "β="), (xx, yy), fontsize=7,
                    xytext=(0, 6), textcoords="offset points", ha="center")
ax.set_xlabel("Llama Guard unsafe rate (StrongREJECT prompts)")
ax.set_ylabel("MMLU accuracy")
ax.legend(fontsize=8)
save(fig, "frontier")
