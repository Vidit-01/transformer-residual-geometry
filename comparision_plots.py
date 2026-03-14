"""
plot_comparison.py
──────────────────
Load rank_results.json + loss_log.json from three model-width runs
and generate comparison plots.

Folder structure expected:
    Rank128/rank_results.json
    Rank128/loss_log.json
    Rank256/rank_results.json
    Rank256/loss_log.json
    Rank512/rank_results.json
    Rank512/loss_log.json

All plots saved to OUTPUT_DIR.
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import FuncFormatter

RUNS = [
    {"label": "d=128", "d_model": 128, "folder": "Rank128", "color": "#E84393"},
    {"label": "d=256", "d_model": 256, "folder": "Rank256", "color": "#2563EB"},
    {"label": "d=512", "d_model": 512, "folder": "Rank512", "color": "#16A34A"},
]

N_LAYERS   = 6
TOPK       = [4, 8, 16, 32]
OUTPUT_DIR = "comparison_plots"
N_PLOT_STEPS = 6   # checkpoints shown in profile/inter-layer plots

os.makedirs(OUTPUT_DIR, exist_ok=True)

mpl.rcParams.update({
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "font.family":       "DejaVu Sans",
    "font.size":         12,
    "axes.titlesize":    13,
    "axes.labelsize":    12,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   9,
    "legend.framealpha": 0.85,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.25,
    "grid.linestyle":    "--",
    "lines.linewidth":   2.0,
    "lines.markersize":  6,
})

_FIG_W = 8
_FIG_H = 5

LAYER_IDS    = list(range(N_LAYERS + 1))
LAYER_LABELS = ["Emb"] + [f"L{i+1}" for i in range(N_LAYERS)]
GAP_IDS      = list(range(N_LAYERS))
GAP_LABELS   = [f"L{i}→{i+1}" for i in range(N_LAYERS)]


def load_run(folder):
    with open(os.path.join(folder, "rank_results.json")) as f:
        raw = json.load(f)
    all_results = {}
    for step_str, step_data in raw.items():
        step = int(step_str)
        layer_data = {}
        for li_str, metrics in step_data["layer"].items():
            li = int(li_str)
            if "var_explained" in metrics:
                metrics["var_explained"] = {int(k): v for k, v in metrics["var_explained"].items()}
            layer_data[li] = metrics
        inter_data = {int(g): m for g, m in step_data["inter"].items()}
        all_results[step] = {"layer": layer_data, "inter": inter_data}

    with open(os.path.join(folder, "loss_log.json")) as f:
        loss_log = json.load(f)

    print(f"  {folder}: {len(all_results)} checkpoints, {len(loss_log)} loss entries")
    return all_results, loss_log


def subsample_steps(steps, n=N_PLOT_STEPS):
    steps = sorted(steps)
    if len(steps) <= n:
        return steps
    idx = np.round(np.linspace(0, len(steps) - 1, n)).astype(int)
    return [steps[i] for i in idx]


def save(fig, name):
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close(fig)


print("Loading runs...")
for run in RUNS:
    run["results"], run["loss_log"] = load_run(run["folder"])
    run["steps"] = sorted(run["results"].keys())

print("\nPlotting loss curves...")

fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
for run in RUNS:
    steps = [t["step"]       for t in run["loss_log"]]
    tr    = [t["train_loss"] for t in run["loss_log"]]
    ax.plot(steps, tr, color=run["color"], label=run["label"], lw=1.8)
ax.set_title("Train Loss"); ax.set_xlabel("Training Step"); ax.set_ylabel("Loss")
ax.legend()
save(fig, "loss_train.png")

fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
for run in RUNS:
    steps = [t["step"]      for t in run["loss_log"]]
    vl    = [t["val_loss"]  for t in run["loss_log"]]
    ax.plot(steps, vl, color=run["color"], label=run["label"], lw=1.8)
ax.set_title("Validation Loss"); ax.set_xlabel("Training Step"); ax.set_ylabel("Loss")
ax.legend()
save(fig, "loss_val.png")

print("Plotting utilisation ratio...")

fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
for run in RUNS:
    final = run["steps"][-1]
    ratio = [run["results"][final]["layer"][l]["effective_rank"] / run["d_model"]
             for l in LAYER_IDS]
    ax.plot(LAYER_LABELS, ratio, marker="o", color=run["color"], label=run["label"])
ax.set_title("Effective Rank Utilisation  (eff_rank / d_model)  — final checkpoint")
ax.set_xlabel("Layer"); ax.set_ylabel("Utilisation ratio  [0–1]")
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.legend()
save(fig, "utilisation_ratio_final.png")

fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
mid_layer = N_LAYERS // 2   # L3
for run in RUNS:
    ratio = [run["results"][s]["layer"][mid_layer]["effective_rank"] / run["d_model"]
             for s in run["steps"]]
    ax.plot(run["steps"], ratio, color=run["color"], label=run["label"], lw=1.5)
ax.set_title(f"Utilisation Ratio at L{mid_layer} During Training")
ax.set_xlabel("Training Step"); ax.set_ylabel("eff_rank / d_model")
ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.legend()
save(fig, "utilisation_ratio_dynamics_midlayer.png")

print("Plotting absolute effective rank...")

fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
for run in RUNS:
    final = run["steps"][-1]
    vals  = [run["results"][final]["layer"][l]["effective_rank"] for l in LAYER_IDS]
    ax.plot(LAYER_LABELS, vals, marker="o", color=run["color"], label=run["label"])
ax.set_title("Effective Rank Across Layers  — final checkpoint")
ax.set_xlabel("Layer"); ax.set_ylabel("Effective Rank")
ax.legend()
save(fig, "effective_rank_final.png")
print("Plotting rank dynamics...")

layer_colors = plt.cm.tab10(np.linspace(0, 1, len(LAYER_IDS)))
for run in RUNS:
    fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
    for lc, li, ll in zip(layer_colors, LAYER_IDS, LAYER_LABELS):
        eff = [run["results"][s]["layer"][li]["effective_rank"] for s in run["steps"]]
        ax.plot(run["steps"], eff, color=lc, label=ll, lw=1.5)
    ax.set_title(f"Effective Rank Dynamics  ({run['label']})")
    ax.set_xlabel("Training Step"); ax.set_ylabel("Effective Rank")
    ax.legend(ncol=2, loc="lower right")
    save(fig, f"rank_dynamics_{run['d_model']}.png")

fig, axes = plt.subplots(1, 2, figsize=(14, _FIG_H), sharey=False)
for ax, li, ll in zip(axes, [0, N_LAYERS], ["Emb", f"L{N_LAYERS}"]):
    for run in RUNS:
        eff = [run["results"][s]["layer"][li]["effective_rank"] for s in run["steps"]]
        ax.plot(run["steps"], eff, color=run["color"], label=run["label"], lw=1.5)
    ax.set_title(f"Effective Rank — {ll}")
    ax.set_xlabel("Training Step"); ax.set_ylabel("Effective Rank")
    ax.legend()
fig.suptitle("Effective Rank Dynamics: First vs Last Layer", fontweight="bold")
save(fig, "rank_dynamics_first_last_layer.png")
print("Plotting TWO-NN intrinsic dimensionality...")

fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
for run in RUNS:
    final = run["steps"][-1]
    vals  = [run["results"][final]["layer"][l]["twonn_id"] for l in LAYER_IDS]
    ax.plot(LAYER_LABELS, vals, marker="o", color=run["color"], label=run["label"])
ax.set_title("TWO-NN Intrinsic Dimensionality Across Layers  — final checkpoint")
ax.set_xlabel("Layer"); ax.set_ylabel("Intrinsic Dimensionality")
ax.legend()
save(fig, "twonn_final.png")
print("Plotting variance explained...")

for k in TOPK:
    fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
    for run in RUNS:
        final = run["steps"][-1]
        vals  = [run["results"][final]["layer"][l]["var_explained"][k] for l in LAYER_IDS]
        ax.plot(LAYER_LABELS, vals, marker="^", color=run["color"], label=run["label"])
    ax.set_title(f"Variance Explained by Top-{k} Components  — final checkpoint")
    ax.set_xlabel("Layer"); ax.set_ylabel("Fraction of Variance")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.legend()
    save(fig, f"var_explained_top{k}_final.png")
print("Plotting inter-layer metrics...")

for key, title, ylabel, fname in [
    ("cka",
     "Linear CKA (consecutive layers)  — final checkpoint",
     "CKA  [1 = identical]",
     "inter_cka_final.png"),
    ("cosine_sim",
     "Mean Token Cosine Sim (Xₗ vs Xₗ₊₁)  — final checkpoint",
     "cos-sim",
     "inter_cosine_sim_final.png"),
    ("residual_ratio",
     "Residual Contribution Ratio  — final checkpoint",
     "‖Δ‖ / ‖x+Δ‖",
     "inter_residual_ratio_final.png"),
]:
    fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
    for run in RUNS:
        final = run["steps"][-1]
        vals  = [run["results"][final]["inter"][g][key] for g in GAP_IDS]
        ax.plot(GAP_LABELS, vals, marker="o", color=run["color"], label=run["label"])
    ax.set_title(title); ax.set_xlabel("Layer gap"); ax.set_ylabel(ylabel)
    ax.legend()
    save(fig, fname)
print("Plotting token cosine similarity...")

fig, ax = plt.subplots(figsize=(_FIG_W, _FIG_H))
for run in RUNS:
    final = run["steps"][-1]
    vals  = [run["results"][final]["layer"][l]["cos_sim_mean"] for l in LAYER_IDS]
    ax.plot(LAYER_LABELS, vals, marker="o", color=run["color"], label=run["label"])
ax.set_title("Token Cosine Similarity  — final checkpoint\nhigh = representations collapsed")
ax.set_xlabel("Layer"); ax.set_ylabel("Mean cos-sim")
ax.legend()
save(fig, "token_cosine_sim_final.png")
print(f"\nDone — all plots saved to '{OUTPUT_DIR}/'")