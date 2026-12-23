"""Merge every candidate (LogReg, Keras ANN/CNN/BiLSTM, DistilBERT FP32/INT8) into ccp_results.json + comparison table + figures."""
import argparse, glob, json, os, subprocess, sys, numpy as np
from common import run_e123, load_npz
TARGETS = dict(acc_min=0.95, auroc_min=0.95, ece_max=0.02, latency_p50_ms_max=50, size_mb_max=150)   # design targets (Section 3 of the report)
NAMES = {"ann": "ANN (fastText-style)", "cnn": "CNN (Conv1D)", "bilstm": "BiLSTM"}
KEYS = ["acc", "macro_f1", "oos_f1", "auroc", "fpr95", "ece"]

def agg(runs):
    out = {}
    for e in ["E1", "E2", "E3"]:
        out[e] = {k: [float(np.mean([r[e][k] for r in runs])), float(np.std([r[e][k] for r in runs]))] for k in KEYS}
    return out

def keras_bench(X, data_dir, reps=300, threads=1):
    for name in NAMES:
        p = f"ccp/{X}/{name}_seed42.keras"
        if not os.path.exists(p): continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", KERAS_BACKEND="tensorflow", TF_CPP_MIN_LOG_LEVEL="3")
        o = subprocess.run([sys.executable, "ccp_keras.py", "--mode", "bench", "--data_dir", data_dir, "--model_path", p, "--reps", str(reps), "--threads", str(threads)], capture_output=True, text=True, env=env)
        line = [l for l in o.stdout.splitlines() if l.startswith("@@")]; assert line, o.stderr[-1500:]
        json.dump(json.loads(line[0][2:]), open(f"ccp/{X}/{name}_bench.json", "w"))

def collect(X):
    C = {}
    runs = json.load(open(f"results/{X}/logreg/e123_runs.json")); inf = json.load(open(f"results/{X}/logits_logreg_info.json")) if os.path.exists(f"results/{X}/logits_logreg_info.json") else {}
    C["LogReg (TF-IDF, non-DL ref.)"] = dict(family="classical", params=inf.get("params"), train_time_s=inf.get("fit_time_s"), n_seeds=1, **agg(runs))
    for name, label in NAMES.items():
        fs = sorted(glob.glob(f"ccp/{X}/{name}_seed*_logits.npz"))
        if not fs: continue
        runs = [run_e123(*load_npz(f)) for f in fs]; infos = [json.load(open(f.replace("_logits.npz", "_info.json"))) for f in fs]
        d = dict(family="keras", params=infos[0]["params"], train_time_s=float(np.mean([i["train_time_s"] for i in infos])), epochs_run=[i["epochs_run"] for i in infos],
                 n_seeds=len(fs), file_mb=infos[0]["file_mb"], curves=infos[0]["history"], **agg(runs))
        bp = f"ccp/{X}/{name}_bench.json"
        if os.path.exists(bp): b = json.load(open(bp)); d.update(latency_e2e_p50_ms=b["end_to_end_ms"]["p50"], latency_e2e_p95_ms=b["end_to_end_ms"]["p95"], load_s=b["load_s"], peak_ram_mb=b["peak_ram_mb"])
        C[label] = d
    db = json.load(open(f"results/{X}/distilbert/e123_runs.json")); logs = [json.load(open(f)) for f in sorted(glob.glob(f"runs/{X}/seed*/train_log.json"))]
    cl = json.load(open(f"runs_curves/{X}/train_log.json")) if os.path.exists(f"runs_curves/{X}/train_log.json") else logs[0]   # fully-logged seed-42 run for the curves
    e4 = json.load(open(f"runs/{X}/seed42/e4_summary.json")) if os.path.exists(f"runs/{X}/seed42/e4_summary.json") else None
    base = dict(params=cl.get("params") or logs[0].get("params"), n_seeds=len(db), epochs_run=[len(l["log"]) for l in logs], curves={k: [e.get(k, float("nan")) for e in cl["log"]] for k in ["train_loss", "train_acc", "val_loss", "val_acc"]})
    C["DistilBERT FP32"] = dict(family="transformer", train_time_s=float(np.mean([sum(e["sec"] for e in l["log"]) for l in logs])), **base, **agg(db))
    if e4:
        for tag, key in [("FP32", "fp32"), ("INT8", "int8")]:
            b = e4["bench"][key]; d = C["DistilBERT FP32"] if tag == "FP32" else dict(family="transformer", params=base["params"], train_time_s=None, n_seeds=1,
                **{e: {k: [e4["quality"]["int8"][e][k], 0.0] for k in KEYS} for e in ["E1", "E2", "E3"]})
            d.update(latency_e2e_p50_ms=b["end_to_end_ms"]["p50"], latency_e2e_p95_ms=b["end_to_end_ms"]["p95"], model_only_p50_ms=b["model_only_ms"]["p50"], file_mb=b["disk_mb"], load_s=b["load_s"], peak_ram_mb=b["peak_ram_mb"], steady_delta_mb=b["steady_delta_mb"])
            if tag == "INT8": C["DistilBERT INT8 (dynamic)"] = d
        C["hardware"] = e4["hardware"]
    return C

def table(C):
    import pandas as pd
    rows = []
    for n, d in C.items():
        if n == "hardware": continue
        f = lambda e, k: f"{d[e][k][0]:.3f}" + (f"±{d[e][k][1]:.3f}" if d['n_seeds'] > 1 else "")
        rows.append({"candidate": n, "params": d.get("params"), "train_s": None if d.get("train_time_s") is None else round(d["train_time_s"]), "seeds": d["n_seeds"],
                     "acc": f("E1", "acc"), "macroF1": f("E1", "macro_f1"), "AUROC(E1)": f("E1", "auroc"), "AUROC(E3)": f("E3", "auroc"), "OOS-F1(E3)": f("E3", "oos_f1"),
                     "ECE(E1→E2)": f"{d['E1']['ece'][0]:.3f}→{d['E2']['ece'][0]:.3f}", "p50 ms": None if d.get("latency_e2e_p50_ms") is None else round(d["latency_e2e_p50_ms"], 1),
                     "size MB": None if d.get("file_mb") is None else round(d["file_mb"], 1)})
    return pd.DataFrame(rows)

def requirements_table(C):
    import pandas as pd
    T = TARGETS; rows = []
    for n, d in C.items():
        if n == "hardware": continue
        lat, mb = d.get("latency_e2e_p50_ms"), d.get("file_mb"); au = max(d["E1"]["auroc"][0], d["E3"]["auroc"][0])
        ck = lambda ok: "n/a" if ok is None else ("PASS" if ok else "fail")
        rows.append({"candidate": n, f"acc>={T['acc_min']}": ck(d["E1"]["acc"][0] >= T["acc_min"]), f"OOS AUROC>={T['auroc_min']}": ck(au >= T["auroc_min"]),
                     f"ECE(E2)<={T['ece_max']}": ck(d["E2"]["ece"][0] <= T["ece_max"]), f"p50<={T['latency_p50_ms_max']}ms": ck(None if lat is None else lat <= T["latency_p50_ms_max"]),
                     f"size<={T['size_mb_max']}MB": ck(None if mb is None else mb <= T["size_mb_max"])})
    return pd.DataFrame(rows)

def plots(C, X, outdir="ccp_figs"):
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True); cs = {n: d for n, d in C.items() if d.get("curves")}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for n, d in cs.items():
        c = d["curves"]; l1 = ax[0].plot(c.get("loss", c.get("train_loss")), label=n + " train"); ax[0].plot(c.get("val_loss") or [], "--", color=l1[0].get_color())
        v = c.get("val_accuracy", c.get("val_acc")); ax[1].plot(v, label=n, color=l1[0].get_color())
    ax[0].set(title=f"Model {X}: loss (solid = train, dashed = validation)", xlabel="epoch"); ax[1].set(title="Validation accuracy (in-scope)", xlabel="epoch"); ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{outdir}/curves_{X}.png", dpi=150); plt.show()
    fig, a = plt.subplots(figsize=(6.5, 4.2))
    for n, d in C.items():
        if n != "hardware" and d.get("latency_e2e_p50_ms"): a.scatter(d["latency_e2e_p50_ms"], d["E1"]["acc"][0], s=60); a.annotate(n, (d["latency_e2e_p50_ms"], d["E1"]["acc"][0]), fontsize=7)
    a.axvline(TARGETS["latency_p50_ms_max"], color="r", ls=":"); a.axhline(TARGETS["acc_min"], color="r", ls=":"); a.set(xscale="log", xlabel="end-to-end p50 latency (ms, 1 CPU thread)", ylabel="accuracy", title=f"Model {X}: accuracy vs latency")
    plt.tight_layout(); plt.savefig(f"{outdir}/tradeoff_{X}.png", dpi=150); plt.show()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tasks", nargs="+", default=["A", "B"]); a = ap.parse_args()
    R = {"targets": TARGETS}
    for X in a.tasks: R[X] = collect(X)
    json.dump(R, open("ccp_results.json", "w"), indent=1); print("wrote ccp_results.json")
