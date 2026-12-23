"""E4: dynamic INT8 quantization, validation-recalibrated threshold, FP32-vs-INT8 quality + CPU benchmark."""
import argparse, json, os, platform, resource, subprocess, sys, time, numpy as np, psutil, torch

def peak_rss_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 1024)

def hw_info():
    cpu = platform.processor() or platform.machine()
    try: ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**20
    except (AttributeError, OSError, ValueError): ram = None
    import transformers
    return dict(cpu=cpu, ram_mb=ram, os=platform.platform(), python=platform.python_version(),
                torch=torch.__version__, transformers=transformers.__version__, threads=torch.get_num_threads())

def worker(a):
    import gc
    rss = lambda: psutil.Process(os.getpid()).memory_info().rss / 2**20
    from model_io import load_model
    from common import read_split
    from_import_mb = rss()
    t0 = time.perf_counter(); tok, model = load_model(a.model_dir, a.variant, a.int8_path); load_s = time.perf_counter() - t0; gc.collect()
    texts = read_split(f"{a.data_dir}/test.csv")[0]; rng = np.random.RandomState(0)
    texts = [texts[i] for i in rng.choice(len(texts), a.n_inputs, replace=False)]   # identical inputs for FP32/INT8
    pre = [tok(t, truncation=True, max_length=a.max_len, return_tensors="pt") for t in texts]   # batch size 1
    def pct(x): return dict(p50=float(np.percentile(x, 50)), p95=float(np.percentile(x, 95)), mean=float(np.mean(x)))
    with torch.no_grad():
        for i in range(a.warmup): model(**pre[i % len(pre)]); tok(texts[i % len(pre)], truncation=True, max_length=a.max_len, return_tensors="pt")
        mo, e2e = [], []
        for i in range(a.reps):
            enc = pre[i % len(pre)]; t = time.perf_counter(); model(**enc); mo.append((time.perf_counter() - t) * 1e3)
        for i in range(a.reps):
            t = time.perf_counter(); enc = tok(texts[i % len(pre)], truncation=True, max_length=a.max_len, return_tensors="pt"); model(**enc); e2e.append((time.perf_counter() - t) * 1e3)
    steady = rss()
    print("@@" + json.dumps(dict(load_s=load_s, import_baseline_mb=from_import_mb, steady_ram_mb=steady, steady_delta_mb=steady - from_import_mb, model_only_ms=pct(mo), end_to_end_ms=pct(e2e),
          peak_ram_mb=peak_rss_mb())))

def main(a):
    from model_io import load_model, predict_logits
    from common import read_split, run_e123
    torch.set_num_threads(a.threads)
    tok, fp32 = load_model(a.model_dir, "fp32")
    q = torch.ao.quantization.quantize_dynamic(fp32, {torch.nn.Linear}, dtype=torch.qint8)
    qpath = os.path.join(a.model_dir, "int8_state.pt"); torch.save(q.state_dict(), qpath); torch.save(q, os.path.join(a.model_dir, "int8_full.pt"))
    if a.bench_only: res = None
    lab = json.load(open(os.path.join(a.exp_dir, "train_log.json")))["labels"]; l2i = {l: i for i, l in enumerate(lab)}
    (vax, val), (tex, tel) = [read_split(f"{a.data_dir}/{s}.csv") for s in ["val", "test"]]
    yva = np.array([l2i.get(l, -1) for l in val]); yte = np.array([l2i.get(l, -1) for l in tel])
    res = {}
    for name, m in ([] if a.bench_only else [("fp32", fp32), ("int8", q)]):
        vz, tz = predict_logits(m, tok, vax), predict_logits(m, tok, tex)   # CPU logits for both variants
        np.savez(f"{a.exp_dir}/logits_{name}.npz", val_logits=vz, val_y=yva, test_logits=tz, test_y=yte)
        res[name] = run_e123(vz, yva, tz, yte)   # int8: thresholds re-selected on INT8 validation outputs (E4)
    size = lambda p: os.path.getsize(p) / 2**20
    wf = next(os.path.join(a.model_dir, f) for f in ["model.safetensors", "pytorch_model.bin"] if os.path.exists(os.path.join(a.model_dir, f)))
    bench = {}
    for v in ["fp32", "int8"]:
        cmd = [sys.executable, __file__, "--worker", "--variant", v, "--model_dir", a.model_dir, "--data_dir", a.data_dir,
               "--threads", str(a.threads), "--reps", str(a.reps), "--warmup", str(a.warmup), "--n_inputs", str(a.n_inputs), "--max_len", str(a.max_len)]
        out = subprocess.run(cmd, capture_output=True, text=True); line = [l for l in out.stdout.splitlines() if l.startswith("@@")]
        assert line, out.stderr[-2000:]; bench[v] = json.loads(line[0][2:])
        bench[v]["disk_mb"] = size(wf if v == "fp32" else qpath)
    if a.bench_only:
        old = json.load(open(f"{a.exp_dir}/e4_summary.json")); old.update(hardware=hw_info(), bench=bench,
            protocol=dict(batch_size=1, max_len=a.max_len, warmup=a.warmup, reps=a.reps, n_inputs=a.n_inputs))
        json.dump(old, open(f"{a.exp_dir}/e4_summary.json", "w"), indent=1)
        for v in ["fp32", "int8"]:
            b = bench[v]; print(f"{v}: disk {b['disk_mb']:.1f}MB  peakRAM {b['peak_ram_mb']:.0f}MB  steadyRAM +{b['steady_delta_mb']:.0f}MB  load {b['load_s']:.2f}s  model-only p50/p95 {b['model_only_ms']['p50']:.1f}/{b['model_only_ms']['p95']:.1f}ms  e2e p50/p95 {b['end_to_end_ms']['p50']:.1f}/{b['end_to_end_ms']['p95']:.1f}ms")
        return
    out = dict(hardware=hw_info(), protocol=dict(batch_size=1, max_len=a.max_len, warmup=a.warmup, reps=a.reps, n_inputs=a.n_inputs),
               quality={k: {e: {m: v for m, v in r.items() if m != "rc_curve"} for e, r in x.items()} for k, x in res.items()}, bench=bench)
    json.dump(out, open(f"{a.exp_dir}/e4_summary.json", "w"), indent=1)
    json.dump({k: {e: r for e, r in x.items()} for k, x in res.items()}, open(f"{a.exp_dir}/e4_full_with_curves.json", "w"))
    f, i = res["fp32"]["E1"], res["int8"]["E1"]
    print("\nE1 FP32 vs INT8 (threshold recalibrated on INT8 val):")
    for m in ["acc", "macro_f1", "oos_f1", "auroc", "fpr95", "ece"]: print(f"  {m:9s} {f[m]:.4f} -> {i[m]:.4f}")
    for v in ["fp32", "int8"]:
        b = bench[v]; print(f"{v}: disk {b['disk_mb']:.1f}MB  peakRAM(incl. load transient) {b['peak_ram_mb']:.0f}MB  steadyRAM {b['steady_ram_mb']:.0f}MB (+{b['steady_delta_mb']:.0f} over import baseline)  load {b['load_s']:.2f}s  "
                           f"model-only p50/p95 {b['model_only_ms']['p50']:.1f}/{b['model_only_ms']['p95']:.1f}ms  e2e p50/p95 {b['end_to_end_ms']['p50']:.1f}/{b['end_to_end_ms']['p95']:.1f}ms")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--worker", action="store_true"); ap.add_argument("--bench_only", action="store_true"); ap.add_argument("--variant", default="fp32")
    ap.add_argument("--exp_dir"); ap.add_argument("--model_dir"); ap.add_argument("--int8_path"); ap.add_argument("--data_dir", required=True)
    ap.add_argument("--threads", type=int, default=1); ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30); ap.add_argument("--n_inputs", type=int, default=100); ap.add_argument("--max_len", type=int, default=128)
    a = ap.parse_args()
    if a.worker: torch.set_num_threads(a.threads); worker(a)
    else:
        a.model_dir = a.model_dir or os.path.join(a.exp_dir, "model"); main(a)
