"""Supplementary figures for Docs/report.md.

Dataset exploration (Figures 1-3) plus the accuracy summary and per-class F1
heatmap (Figures 4 and 10), which are not produced by Shared.plot_results.

Run from the repository root after `python3 -m Shared.evaluate`:
    python3 -m Shared.report_figures
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from Data.data import ACTIVITIES, SIGNALS, load_all, load_splits

OUT = Path("Output/Figures")
OUT.mkdir(parents=True, exist_ok=True)

Xr, y, subj = load_all("raw")
Xf, _, _ = load_all("features")
split = json.loads(Path("Data/Splits/subjects.json").read_text())

stats = {"total_windows": int(len(y)), "subjects": int(len(np.unique(subj)))}
rows = []
for name in ("train", "val", "test"):
    m = np.isin(subj, split[name])
    counts = np.bincount(y[m], minlength=6).tolist()
    rows.append((name, int(m.sum()), len(split[name]), counts))
    stats[name] = {"windows": int(m.sum()), "subjects": len(split[name]), "counts": counts}
stats["overall_counts"] = np.bincount(y, minlength=6).tolist()
stats["windows_per_subject"] = {int(s): int((subj == s).sum()) for s in np.unique(subj)}
Path("Output/Tables/dataset_stats.json").write_text(json.dumps(stats, indent=2))

for name, n, ns, counts in rows:
    print(name, n, ns, counts)
print("overall", stats["overall_counts"])
wps = list(stats["windows_per_subject"].values())
print("windows/subject min/med/max", min(wps), int(np.median(wps)), max(wps))

# ---- Figure 1: class distribution per split (grouped bars) ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
width = 0.26
x = np.arange(6)
for i, (name, n, ns, counts) in enumerate(rows):
    ax1.bar(x + (i - 1) * width, counts, width, label=f"{name} ({ns} subjects, {n} windows)")
ax1.set_xticks(x, ACTIVITIES, rotation=20, ha="right")
ax1.set(xlabel="Activity", ylabel="Windows", title="Class distribution by split")
ax1.legend(fontsize=8)
ax1.grid(alpha=0.2, axis="y")

order = np.argsort([-stats["windows_per_subject"][s] for s in sorted(stats["windows_per_subject"])])
subs = np.array(sorted(stats["windows_per_subject"]))
vals = np.array([stats["windows_per_subject"][s] for s in subs])
colors = ["#1f77b4" if s in split["train"] else "#ff7f0e" if s in split["val"] else "#2ca02c" for s in subs]
ax2.bar(np.arange(len(subs)), vals, color=colors)
ax2.set_xticks(np.arange(len(subs)), subs, fontsize=7)
ax2.set(xlabel="Subject ID", ylabel="Windows", title="Windows per subject (blue=train, orange=val, green=test)")
ax2.grid(alpha=0.2, axis="y")
fig.suptitle("UCI HAR dataset composition")
fig.savefig(OUT / "dataset_overview.png", dpi=160)
plt.close(fig)

# ---- Figure 2: example raw signal windows, one per activity ----
fig, axes = plt.subplots(2, 3, figsize=(13, 5.6), layout="constrained", sharex=True)
show = [0, 1, 2]  # body_acc x/y/z
for k, ax in enumerate(axes.flat):
    idx = np.flatnonzero(y == k)[3]
    for c in show:
        ax.plot(np.arange(128) / 50.0, Xr[idx, c], lw=0.9, label=SIGNALS[c])
    ax.set_title(f"{ACTIVITIES[k]} (subject {subj[idx]})", fontsize=10)
    ax.grid(alpha=0.2)
    if k >= 3:
        ax.set_xlabel("Time (s)")
    if k % 3 == 0:
        ax.set_ylabel("Body acc (g)")
axes.flat[0].legend(fontsize=7, ncol=3)
fig.suptitle("Raw body-acceleration windows (2.56 s, 128 samples at 50 Hz)")
fig.savefig(OUT / "signal_examples.png", dpi=160)
plt.close(fig)

# ---- Figure 3: PCA of the 561 engineered features, test subjects only ----
sp = load_splits("features")
Xt, yt = sp["test"]
Z = Xt - Xt.mean(0)
U, S, Vt = np.linalg.svd(Z, full_matrices=False)
P = Z @ Vt[:2].T
spr = load_splits("raw")
Xtr_raw, ytr_raw = spr["test"]
# simple descriptor for raw: per-channel mean/std over time
R = np.concatenate([Xtr_raw.mean(2), Xtr_raw.std(2)], axis=1)
R = R - R.mean(0)
_, _, Vr = np.linalg.svd(R, full_matrices=False)
PR = R @ Vr[:2].T

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
for k in range(6):
    m = yt == k
    a.scatter(P[m, 0], P[m, 1], s=5, alpha=0.6, label=ACTIVITIES[k])
    b.scatter(PR[ytr_raw == k, 0], PR[ytr_raw == k, 1], s=5, alpha=0.6, label=ACTIVITIES[k])
ev = (S ** 2 / (S ** 2).sum())[:2] * 100
a.set(xlabel=f"PC1 ({ev[0]:.0f}%)", ylabel=f"PC2 ({ev[1]:.0f}%)", title="561 engineered features (PCA)")
b.set(xlabel="PC1", ylabel="PC2", title="Raw signals, per-channel mean/std summary (PCA)")
for ax in (a, b):
    ax.grid(alpha=0.2)
a.legend(fontsize=8, markerscale=2)
fig.suptitle("Held-out test windows in two dimensions")
fig.savefig(OUT / "feature_space.png", dpi=160)
plt.close(fig)
print("figures saved")

# ----------------------------------------------------------------------
# Accuracy summary and per-class metrics

ev = json.loads(Path("Output/Runs/eval/test_metrics.json").read_text())
acts = ev["activities"]
res = ev["results"]

order = ["mlp", "cnn", "lstm", "transformer"]
res.sort(key=lambda r: (order.index(r["model"]), r["variant"] != "baseline"))

# ---- per-class precision / recall / F1 ----
rows = []
for r in res:
    C = np.array(r["confusion_matrix"], dtype=float)
    tp = np.diag(C)
    rec = tp / C.sum(1)
    prec = np.divide(tp, C.sum(0), out=np.zeros(6), where=C.sum(0) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(6), where=(prec + rec) > 0)
    rows.append({"model": r["model"], "variant": r["variant"],
                 "macro_f1": float(f1.mean()),
                 "precision": prec.round(4).tolist(), "recall": rec.round(4).tolist(),
                 "f1": f1.round(4).tolist()})
Path("Output/Tables/per_class_metrics.json").write_text(json.dumps(
    {"activities": acts, "rows": rows}, indent=2))

print("model/variant        macroF1  " + "  ".join(f"{a[:5]:>6s}" for a in acts))
for row in rows:
    print(f"{row['model']+'/'+row['variant']:20s} {row['macro_f1']:.4f}  "
          + "  ".join(f"{v:6.3f}" for v in row["f1"]))

# ---- Figure: validation vs held-out test accuracy ----
short = {"transformer": "TRANSF.", "mlp": "MLP", "cnn": "CNN", "lstm": "LSTM"}
labels = [f"{short[r['model']]}\n{r['variant']}" for r in res]
val = [100 * r["best_val_accuracy"] for r in res]
test = [100 * r["test_accuracy"] for r in res]
x = np.arange(len(res))
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained",
                              gridspec_kw={"width_ratios": [1.5, 1]})
ax.bar(x - 0.2, val, 0.4, label="Validation (4 subjects, model selection)", color="#9ecae1")
ax.bar(x + 0.2, test, 0.4, label="Held-out test (9 subjects)", color="#2171b5")
for xi, (v, t) in enumerate(zip(val, test)):
    ax.text(xi - 0.2, v + 0.4, f"{v:.1f}", ha="center", fontsize=7)
    ax.text(xi + 0.2, t + 0.4, f"{t:.1f}", ha="center", fontsize=7, fontweight="bold")
ax.set_xticks(x, labels, fontsize=8)
ax.set(ylabel="Accuracy (%)", ylim=(80, 103), title="Validation-selected accuracy vs held-out test accuracy")
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=0.2, axis="y")

gap = [v - t for v, t in zip(val, test)]
colors = ["#2ca02c" if r["input_kind"] == "features" else "#d62728" for r in res]
ax2.barh(x, gap, color=colors)
ax2.set_yticks(x, labels, fontsize=8)
ax2.invert_yaxis()
ax2.set(xlabel="Validation − test accuracy (percentage points)",
        title="Optimism of the validation estimate\n(green = engineered features, red = raw signals)")
ax2.grid(alpha=0.2, axis="x")
fig.savefig(OUT / "accuracy_summary.png", dpi=160)
plt.close(fig)

# ---- Figure: per-class F1 heatmap ----
F = np.array([r["f1"] for r in rows])
fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
im = ax.imshow(F, cmap="RdYlGn", vmin=0.6, vmax=1.0, aspect="auto")
for i, j in np.ndindex(F.shape):
    ax.text(j, i, f"{F[i, j]:.2f}", ha="center", va="center", fontsize=8)
ax.set_xticks(range(6), acts, rotation=20, ha="right")
ax.set_yticks(range(len(rows)), [f"{r['model'].upper()} {r['variant']}" for r in rows], fontsize=8)
fig.colorbar(im, ax=ax, label="F1")
ax.set_title("Per-activity F1 on the held-out test subjects")
fig.savefig(OUT / "per_class_f1.png", dpi=160)
plt.close(fig)
print("figures saved")
