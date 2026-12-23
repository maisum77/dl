"""Generate all figures for the IEEE-style CCP paper from the real artifacts."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))
from common import energy_score, msp_score, select_threshold, softmax  # noqa: E402

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_A = "#1f4e79"
C_B = "#8b2e2e"
GRAY = "#6b6b6b"


def save(fig, name):
    fig.savefig(OUT / name, dpi=300)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- pipeline
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.15))
    ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
    boxes = [
        (1, 16, 15, 11, "Raw Linux\ncommands\n(Linux + Bash)"),
        (19, 16, 15, 11, "Parse command\nmap to one of\n13 intents"),
        (37, 16, 15, 11, "Dedupe +\nleakage filter\n(TF-IDF cos >= 0.90)"),
        (55, 16, 15, 11, "Splits\ntrain 13,191\nval 2,840 / test 2,829"),
        (1, 1, 15, 11, "DistilBERT\nfine-tune\n(class-weighted CE)"),
        (19, 1, 15, 11, "OOS scores\nE1 MSP / E2 temp.\nE3 energy"),
        (37, 1, 15, 11, "Threshold tau\non validation\n(max OOS-F1)"),
        (55, 1, 15, 11, "Gradio app\nHugging Face\nSpaces (CPU)"),
    ]
    for x, y, w, h, txt in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
                                   linewidth=0.9, edgecolor="#333333", facecolor="#eef2f6"))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.6, linespacing=1.25)
    for x0, x1, y in [(16.5, 18.5, 21.5), (34.5, 36.5, 21.5), (52.5, 54.5, 21.5)]:
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#333333"))
    # route from the splits box around the row above the modelling boxes
    ax.plot([62.5, 62.5], [16, 13.3], color="#333333", lw=0.9)
    ax.plot([62.5, 8.5], [13.3, 13.3], color="#333333", lw=0.9)
    ax.add_patch(FancyArrowPatch((8.5, 13.3), (8.5, 12.4), arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#333333"))
    for x0, x1 in [(16.5, 18.5), (34.5, 36.5), (52.5, 54.5)]:
        ax.add_patch(FancyArrowPatch((x0, 6.5), (x1, 6.5), arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#333333"))
    ax.text(0, 29, "(a) data preparation", fontsize=7, color=GRAY, style="italic")
    ax.text(0, 14.3, "(b) modelling, calibration and deployment", fontsize=7, color=GRAY, style="italic")
    save(fig, "fig01_pipeline.png")


# ---------------------------------------------------------------- bars
def bars(task, name):
    d = json.load(open(ROOT / "ccp_results.json"))[task]
    order = ["LogReg (TF-IDF, non-DL ref.)", "ANN (fastText-style)", "CNN (Conv1D)", "BiLSTM",
             "DistilBERT FP32", "DistilBERT INT8 (dynamic)"]
    short = ["LogReg", "ANN", "CNN", "BiLSTM", "DistilBERT", "DistilBERT\nINT8"]
    metrics = [("acc", "Accuracy"), ("macro_f1", "Macro-F1"), ("auroc", "E3 AUROC")]
    x = np.arange(len(order)); w = 0.26
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    shades = ["#1f4e79", "#7fa8c9", "#c9d7e4"]
    for k, (key, lab) in enumerate(metrics):
        vals = [d[m]["E3" if key == "auroc" else "E1"][key][0] for m in order]
        ax.bar(x + (k - 1) * w, vals, w, label=lab, color=shades[k], edgecolor="white", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(short, rotation=28, ha="right")
    ax.set_ylim(0.6 if task == "A" else 0.3, 1.0)
    ax.set_ylabel("score")
    ax.grid(axis="y", lw=0.3, alpha=0.5)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    save(fig, name)


# ---------------------------------------------------------------- seeds
def fig_seeds():
    rows = []
    for s in (42, 43, 44):
        log = json.load(open(ROOT / f"runs/B/seed{s}/train_log.json"))
        d = np.load(ROOT / f"runs/B/seed{s}/logits.npz", allow_pickle=True)
        z, y = d["val_logits"], d["val_y"]
        m = y >= 0
        rows.append(dict(seed=s, acc=log["best_val_acc"], macro=float(
            __import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(y[m], z.argmax(1)[m], average="macro")),
            auroc=float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score((~m).astype(int), energy_score(z)))))
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    xs = np.arange(3); w = 0.26
    for k, (col, lab, c) in enumerate([("acc", "Val accuracy", "#1f4e79"),
                                      ("macro", "Val macro-F1", "#7fa8c9"),
                                      ("auroc", "Val OOS AUROC (E3)", "#c9d7e4")]):
        ax.bar(xs + (k - 1) * w, df[col], w, label=lab, color=c, edgecolor="white", linewidth=0.4)
        for xi, v in zip(xs + (k - 1) * w, df[col]):
            ax.text(xi, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=5.6, rotation=90)
    ax.axvspan(1.6, 2.4, color="#f2d9d9", alpha=0.55, zorder=0)
    ax.set_xticks(xs); ax.set_xticklabels([f"seed {s}" for s in df.seed])
    ax.set_ylim(0.7, 1.0); ax.set_ylabel("validation score")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax.text(2, 0.705, "selected", ha="center", fontsize=6, color=C_B, style="italic")
    save(fig, "fig04_seeds.png")


# ---------------------------------------------------------------- ROC
def fig_roc():
    d = np.load(ROOT / "runs/B/seed44/logits.npz", allow_pickle=True)
    z, y = d["test_logits"], d["test_y"]
    oos = (y < 0).astype(int)
    T = 1.2169284781193164  # fitted on validation, common.run_e123
    specs = [("E1: raw MSP", msp_score(z), "#1f4e79", "-"),
             ("E2: temp. MSP", msp_score(z, T), "#7fa8c9", "--"),
             ("E3: energy", energy_score(z), "#8b2e2e", "-.")]
    fig, ax = plt.subplots(figsize=(3.2, 2.5))
    for lab, s, c, ls in specs:
        fpr, tpr, _ = roc_curve(oos, s)
        auc = np.trapezoid(tpr, fpr)
        ax.plot(fpr, tpr, color=c, ls=ls, lw=1.0, label=f"{lab} (AUROC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=GRAY, lw=0.6, ls=":")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    ax.set_title("Model B, seed 44, test split")
    save(fig, "fig05_roc.png")


# ---------------------------------------------------------------- reliability
def fig_reliability():
    d = np.load(ROOT / "runs/B/seed44/logits.npz", allow_pickle=True)
    z, y = d["test_logits"], d["test_y"]
    m = y >= 0
    z, y = z[m], y[m]
    T = 1.2169284781193164
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    bins = np.linspace(0, 1, 16)  # same 15-bin ECE as common.ece_score
    for lab, p, c, ls in [("E1 (T=1)", softmax(z, axis=1), "#1f4e79", "-"),
                         ("E2 (T=1.217)", softmax(z / T, axis=1), "#8b2e2e", "--")]:
        conf, pred = p.max(1), p.argmax(1)
        ok = pred == y
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (conf > lo) & (conf <= hi)
            if sel.sum() >= 10:
                xs.append(conf[sel].mean()); ys.append(ok[sel].mean())
        ece = sum(((conf > lo) & (conf <= hi)).mean() * abs(ok[(conf > lo) & (conf <= hi)].mean() - conf[(conf > lo) & (conf <= hi)].mean())
                  for lo, hi in zip(bins[:-1], bins[1:]) if ((conf > lo) & (conf <= hi)).any())
        ax.plot([0, 1], [0, 1], color=GRAY, lw=0.6, ls=":")
        ax.plot(xs, ys, marker="o", ms=3, lw=1.0, ls=ls, color=c, label=f"{lab}, ECE {ece:.3f}")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax.set_title("Model B, seed 44, in-scope test")
    save(fig, "fig06_reliability.png")


# ---------------------------------------------------------------- training curves
def fig_curves():
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.0))
    colors = {42: "#9ecae1", 43: "#4292c6", 44: "#08306b"}
    for s in (42, 43, 44):
        log = json.load(open(ROOT / f"runs/B/seed{s}/train_log.json"))["log"]
        ep = [r["epoch"] for r in log]
        axes[0].plot(ep, [r["val_acc"] for r in log], marker="o", ms=2.5, lw=1.0, color=colors[s], label=f"seed {s}")
        axes[1].plot(ep, [r["val_loss"] for r in log], marker="o", ms=2.5, lw=1.0, color=colors[s], label=f"seed {s}")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("validation accuracy")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("validation loss")
    axes[0].legend(frameon=False, fontsize=6)
    for a in axes:
        a.set_xticks([1, 2, 3, 4]); a.grid(lw=0.3, alpha=0.5)
    save(fig, "fig07_curves_B.png")


# ---------------------------------------------------------------- confusion
def fig_confusion():
    d = np.load(ROOT / "runs/B/seed44/logits.npz", allow_pickle=True)
    z, y = d["test_logits"], d["test_y"]
    labels = [str(l) for l in d["labels"]]
    m = y >= 0
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y[m], z.argmax(1)[m], labels=range(len(labels)))
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(13)); ax.set_yticks(range(13))
    ax.set_xticklabels(labels, rotation=90, fontsize=5.5)
    ax.set_yticklabels(labels, fontsize=5.5)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02).set_label("row-normalised", fontsize=6)
    save(fig, "fig08_confusion.png")


# ---------------------------------------------------------------- efficiency
def fig_efficiency():
    d = json.load(open(ROOT / "runs/B/seed42/e4_summary.json"))
    names = ["FP32", "INT8"]
    disk = [d["bench"]["fp32"]["disk_mb"], d["bench"]["int8"]["disk_mb"]]
    lat = [d["bench"]["fp32"]["model_only_ms"]["p50"], d["bench"]["int8"]["model_only_ms"]["p50"]]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9))
    for ax, vals, lab, fmt in [(axes[0], disk, "checkpoint size (MB)", "{:.0f}"),
                              (axes[1], lat, "p50 latency (ms)", "{:.1f}")]:
        b = ax.bar(names, vals, color=["#1f4e79", "#8b2e2e"], width=0.55)
        ax.bar_label(b, fmt=fmt, fontsize=6, padding=1)
        ax.set_ylabel(lab); ax.grid(axis="y", lw=0.3, alpha=0.5)
        ax.set_ylim(0, max(vals) * 1.25)
    axes[1].set_yscale("log")
    save(fig, "fig09_efficiency.png")


if __name__ == "__main__":
    fig_pipeline()
    bars("A", "fig02_taskA.png")
    bars("B", "fig03_taskB.png")
    fig_seeds()
    fig_roc()
    fig_reliability()
    fig_curves()
    fig_confusion()
    fig_efficiency()
