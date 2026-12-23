"""E1-E3 from saved logits. Pass several npz (one per seed) to get mean +- std."""
import argparse, json, os, numpy as np
from common import load_npz, run_e123
ap = argparse.ArgumentParser(); ap.add_argument("--logits", nargs="+", required=True)
ap.add_argument("--out_dir", required=True); a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
runs = [run_e123(*load_npz(p)) for p in a.logits]
json.dump(runs, open(f"{a.out_dir}/e123_runs.json", "w"), indent=1)
cols = ["acc", "macro_f1", "oos_p", "oos_r", "oos_f1", "auroc", "fpr95", "ece", "coverage", "sel_risk"]
lines = ["| Exp | " + " | ".join(cols) + " | T | tau |", "|" + "---|" * (len(cols) + 3)]
for e in ["E1", "E2", "E3"]:
    cells = []
    for c in cols:
        v = np.array([r[e][c] for r in runs]); cells.append(f"{v.mean():.3f}" + (f"±{v.std():.3f}" if len(v) > 1 else ""))
    lines.append(f"| {e} | " + " | ".join(cells) + f" | {np.mean([r[e]['T'] for r in runs]):.2f} | {np.mean([r[e]['tau'] for r in runs]):.3f} |")
t = "\n".join(lines); print(t); open(f"{a.out_dir}/e123_table.md", "w").write(t + f"\n\n({len(runs)} run(s))\n")
