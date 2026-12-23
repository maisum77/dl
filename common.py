"""Torch-free metrics + experiments E1-E3 (shared by all scripts).
Conventions: labels y are ints, -1 = OOS. Score: HIGHER = MORE OOS. Reject if score >= tau."""
import numpy as np, pandas as pd
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize_scalar
from sklearn.metrics import (roc_auc_score, roc_curve, f1_score,
                             precision_recall_fscore_support, confusion_matrix)

OOS_LABEL = "oos"

def read_split(path):
    df = pd.read_csv(path)
    return df["text"].astype(str).tolist(), df["label"].astype(str).tolist()

def msp_score(z, T=1.0):    return 1.0 - softmax(z / T, axis=1).max(1)
def energy_score(z, T=1.0): return -T * logsumexp(z / T, axis=1)

def fit_temperature(z, y):
    """Fit scalar T by minimising NLL on in-scope validation logits."""
    m = y >= 0; z, y = z[m], y[m]
    def nll(logT):
        T = np.exp(logT)
        return -(z / T - logsumexp(z / T, axis=1, keepdims=True))[np.arange(len(y)), y].mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))

def ece_score(probs, y, n_bins=15):
    conf, pred = probs.max(1), probs.argmax(1); ok = pred == y
    edges = np.linspace(0, 1, n_bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)

def select_threshold(score, is_oos):
    """tau maximising OOS F1 on validation (reject if score >= tau)."""
    o = is_oos[np.argsort(score)].astype(int); s = np.sort(score); n = len(s); P = o.sum()
    cum = np.concatenate([[0], np.cumsum(o)])
    c = np.unique(s); idx = np.searchsorted(s, c, "left")
    tp = P - cum[idx]; rej = n - idx
    prec = tp / np.maximum(rej, 1); rec = tp / max(P, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    j = int(np.argmax(f1)); return float(c[j]), float(f1[j])

def rc_curve(score, probs, y, n=50):
    """Risk-coverage curve on in-scope examples."""
    m = y >= 0; sc, ok = score[m], probs[m].argmax(1) == y[m]
    out = []
    for q in np.linspace(0.02, 1.0, n):
        t = np.quantile(sc, q); acc = sc <= t
        out.append((float(acc.mean()), float(1 - ok[acc].mean())))
    return out

def metrics_at(score, tau, probs, y):
    oos = y < 0; rej = score >= tau; ins = ~oos
    p, r, f, _ = precision_recall_fscore_support(oos, rej, average="binary", zero_division=0)
    fpr, tpr, _ = roc_curve(oos, score)
    pred = probs[ins].argmax(1); acc_mask = ~rej[ins]
    return dict(
        acc=float((pred == y[ins]).mean()), macro_f1=float(f1_score(y[ins], pred, average="macro")),
        oos_p=float(p), oos_r=float(r), oos_f1=float(f),
        auroc=float(roc_auc_score(oos, score)),
        fpr95=float(fpr[np.searchsorted(tpr, 0.95, "left")]),
        ece=ece_score(probs[ins], y[ins]),
        coverage=float(acc_mask.mean()),
        sel_risk=float(1 - (pred == y[ins])[acc_mask].mean()) if acc_mask.any() else float("nan"),
        confusion=confusion_matrix(oos, rej, labels=[False, True]).tolist())  # [[TN,FP],[FN,TP]]

def run_e123(val_z, val_y, test_z, test_y):
    """E1 raw MSP | E2 temperature-scaled MSP | E3 energy (T=1). tau always chosen on validation."""
    res = {}; vo = val_y < 0
    T = fit_temperature(val_z, val_y)
    specs = {"E1": (1.0, msp_score, 1.0), "E2": (T, msp_score, T), "E3": (1.0, energy_score, 1.0)}
    for name, (_, fn, Tuse) in specs.items():
        sv = fn(val_z, Tuse if name != "E3" else 1.0); st = fn(test_z, Tuse if name != "E3" else 1.0)
        tau, vf1 = select_threshold(sv, vo)
        probs = softmax(test_z / (T if name == "E2" else 1.0), axis=1)  # E3: ECE of raw softmax (energy is not a probability)
        res[name] = dict(T=Tuse if name != "E3" else 1.0, tau=tau, val_oos_f1=vf1,
                         **metrics_at(st, tau, probs, test_y), rc_curve=rc_curve(st, probs, test_y))
    res["E2"]["T_fitted"] = T
    return res

def load_npz(p):
    d = np.load(p, allow_pickle=True)
    return d["val_logits"], d["val_y"], d["test_logits"], d["test_y"]
