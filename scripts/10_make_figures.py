# Report figures: tuning curves, learning curve, per-player scores, confusion matrix, example chords
#   needs: svm_mic.json, mlp_mic.json, baselines.json, analysis.json; writes results/figures/*.png
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from src.config import CACHE_DIR, CLASS_NAMES, PITCHES, RESULTS_DIR
from src.data import display_name
from src.models import build_model

FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

svm = json.load(open(RESULTS_DIR / "svm_mic.json"))
mlp = json.load(open(RESULTS_DIR / "mlp_mic.json"))


def inner_curve(res, x_key, fixed):
    # average inner-CV train/val macro-F1 over the 6 outer folds for one sweep
    xs, train, val = [], [], []
    settings = [row["params"] for row in res["folds"][0]["inner_cv"]]
    for params in settings:
        if any(params.get(k) != v for k, v in fixed.items()):
            continue
        rows = [r for f in res["folds"] for r in f["inner_cv"] if r["params"] == params]
        xs.append(params[x_key])
        train.append(np.mean([r["train_f1"] for r in rows]))
        val.append(np.mean([r["val_f1"] for r in rows]))
    return xs, train, val


plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7})
COL = 3.5    # IEEE column width in inches; figures are saved at final size

# 1) tuning curves: train vs validation macro-F1 against model capacity (inner CV, mean over folds)
plt.figure(figsize=(COL, 1.85))
xs, train, val = inner_curve(svm, "clf__C", {"clf__kernel": "rbf", "clf__gamma": "0.01"})
C = np.array([float(x) for x in xs])
order = np.argsort(C)
train, val = np.array(train)[order], np.array(val)[order]
plt.subplot(1, 2, 1)
plt.semilogx(C[order], train, "o-", markersize=4, label="training")
plt.semilogx(C[order], val, "s--", markersize=4, label="validation")
# star on the best validation score
plt.plot(C[order][np.argmax(val)], val.max(), "k*", markersize=9)
plt.xlabel("slack penalty $C$")
plt.ylabel("macro-F1 (inner CV)")
plt.title(r"(a) SVM, RBF kernel, $\gamma=0.01$")
plt.ylim(0.3, 1.04)
plt.grid(True, linestyle=":", alpha=0.6)

xs, train, val = inner_curve(mlp, "clf__hidden_layer_sizes", {"clf__alpha": "0.01"})
one_layer = [i for i, x in enumerate(xs) if x.endswith(",)")]
W = np.array([int(xs[i].strip("(,)")) for i in one_layer])
train, val = np.array(train)[one_layer], np.array(val)[one_layer]
plt.subplot(1, 2, 2)
plt.semilogx(W, train, "o-", markersize=4, label="training", base=2)
plt.semilogx(W, val, "s--", markersize=4, label="validation", base=2)
plt.plot(W[np.argmax(val)], val.max(), "k*", markersize=9, label="best validation")
plt.xticks(W, W)
plt.xlabel("hidden units (one layer)")
plt.title(r"(b) MLP, $\lambda=0.01$")
plt.ylim(0.3, 1.04)
plt.grid(True, linestyle=":", alpha=0.6)
# one legend for both panels, in the empty space under the MLP curves
plt.legend(loc="lower right", fontsize=6)
plt.tight_layout()
plt.savefig(FIG_DIR / "tuning_curves.png", dpi=300)
plt.close()

# 2) learning curve: training loss per epoch for three learning rates (player 0 held out, no test data used)
X = np.load(CACHE_DIR / "X_chroma_mic.npy")
y = np.load(CACHE_DIR / "y_labels.npy")
groups = np.load(CACHE_DIR / "player_groups.npy")
params = {"clf__hidden_layer_sizes": "(16,)", "clf__alpha": "0.01"}
plt.figure(figsize=(COL, 2.1))
for lr, style in [(0.01, ":"), (0.05, "-"), (0.1, "--")]:
    model = build_model("mlp", params).set_params(clf__learning_rate_init=lr)
    model.fit(X[groups != 0], y[groups != 0])
    loss = model["clf"].loss_curve_
    print(f"learning rate {lr}: {len(loss)} epochs, final loss {loss[-1]:.3f}")
    plt.semilogx(range(1, len(loss) + 1), loss, style, label=rf"$\alpha={lr}$")
plt.xlabel("epoch")
plt.ylabel("training loss")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "learning_curve.png", dpi=300)
plt.close()

# 3) macro-F1 of each held-out player
baseline = json.load(open(RESULTS_DIR / "baselines.json"))["mic"]
# grouped bars, since the players have no order
plt.figure(figsize=(COL, 1.5))
for k, (res, name) in enumerate([(baseline["template"], "template matching"), (svm, "SVM"), (mlp, "MLP")]):
    plt.bar(np.arange(6) + (k - 1) * 0.27, [f["macro_f1"] for f in res["folds"]], width=0.27, label=name)
plt.xticks(range(6))
plt.xlabel("held-out player (test set of one fold)")
plt.ylabel("macro-F1")
plt.ylim(0.5, 1.0)
plt.grid(True, axis="y", linestyle=":", alpha=0.6)
plt.legend(ncol=3, loc="upper center", fontsize=6)
plt.tight_layout()
plt.savefig(FIG_DIR / "per_player.png", dpi=300)
plt.close()

# 4) row-normalized 24x24 confusion matrix for the MLP (rows = true chord), major chords then minor
cm = np.array(mlp["confusion"], dtype=float)
cm_norm = cm / cm.sum(axis=1, keepdims=True)
order = list(range(0, 24, 2)) + list(range(1, 24, 2))
names = [display_name(CLASS_NAMES[c]) for c in order]
plt.figure(figsize=(COL, 3.2))
plt.imshow(cm_norm[np.ix_(order, order)], cmap="Blues", vmin=0, vmax=1)
cbar = plt.colorbar(fraction=0.046, pad=0.03)
cbar.ax.tick_params(labelsize=6)
cbar.set_label("fraction of the true chord's segments (rows sum to 1)", fontsize=6)
plt.xticks(range(24), names, rotation=90, fontsize=6)
plt.yticks(range(24), names, fontsize=6)
plt.axhline(11.5, color="gray", linewidth=0.6)
plt.axvline(11.5, color="gray", linewidth=0.6)
# label the major and minor blocks
plt.text(5.5, -1, "major", ha="center", va="bottom", fontsize=6, color="gray")
plt.text(17.5, -1, "minor", ha="center", va="bottom", fontsize=6, color="gray")
plt.xlabel("chord predicted by the MLP")
plt.ylabel("true chord")
plt.tight_layout()
plt.savefig(FIG_DIR / "confusion_mlp.png", dpi=300)
plt.close()

# 5) example chords picked in 09_analysis.py: mean chroma, orange = notes of the true chord
panel = {"correct": "(a) correct", "same root, wrong major/minor": "(b) same root, wrong major/minor",
         "relative major/minor": "(c) relative major/minor", "other error": "(d) other error"}
fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.75), sharey=True)
for ax, ex in zip(axes, json.load(open(RESULTS_DIR / "analysis.json"))["examples"]):
    root, minor = divmod(CLASS_NAMES.index(ex["true"]), 2)
    notes = {(root + k) % 12 for k in ([0, 3, 7] if minor else [0, 4, 7])}
    ax.bar(PITCHES, X[ex["index"], :12], color=["tab:orange" if k in notes else "tab:blue" for k in range(12)])
    ax.set_title(f"{panel[ex['kind']]}\ntrue {display_name(ex['true'])}, MLP answer {display_name(ex['pred'])}", fontsize=7)
    ax.set_xticks(range(12), PITCHES, rotation=90, fontsize=6)
    ax.tick_params(axis="y", labelsize=6)
    ax.set_xlabel("pitch class", fontsize=7)
axes[0].set_ylabel("mean chroma energy\n(normalized, 0-1)", fontsize=7)
# headroom above the bars for the legend
axes[0].set_ylim(0, 1.25)
axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axes[1].legend([Patch(color="tab:orange"), Patch(color="tab:blue")], ["true chord tones", "other pitch classes"],
               fontsize=6, loc="upper right", handlelength=1)
fig.tight_layout()
fig.savefig(FIG_DIR / "examples.png", dpi=300)
plt.close()

print("saved:", sorted(p.name for p in FIG_DIR.glob("*.png")))
