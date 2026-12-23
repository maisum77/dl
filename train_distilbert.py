"""Fine-tune DistilBERT on in-scope train data only; dump val/test logits (incl. OOS rows) for E1-E3."""
import argparse, copy, json, os, random, time, numpy as np, torch
from model_io import predict_logits
from common import read_split, OOS_LABEL
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--base_model", default="distilbert-base-uncased"); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--max_len", type=int, default=128)
ap.add_argument("--class_weight", action="store_true", help="inverse-frequency weights (use for Model B)")
a = ap.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
dev = "cuda" if torch.cuda.is_available() else "mps" if mps_available else "cpu"; os.makedirs(a.out_dir, exist_ok=True)

(trx, trl), (vax, val), (tex, tel) = [read_split(f"{a.data_dir}/{s}.csv") for s in ["train", "val", "test"]]
labels = sorted(set(trl)); assert OOS_LABEL not in labels, "OOS must not be in train"
l2i = {l: i for i, l in enumerate(labels)}; enc = lambda ls: np.array([l2i.get(l, -1) for l in ls])
ytr, yva, yte = enc(trl), enc(val), enc(tel)

tok = AutoTokenizer.from_pretrained(a.base_model)
model = AutoModelForSequenceClassification.from_pretrained(
    a.base_model, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i).to(dev)
w = None
if a.class_weight:
    cnt = np.bincount(ytr, minlength=len(labels)); w = torch.tensor(len(ytr) / (len(labels) * cnt), dtype=torch.float, device=dev)
lossf = torch.nn.CrossEntropyLoss(weight=w)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
steps = a.epochs * ((len(trx) + a.bs - 1) // a.bs)
sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

best, best_state, log = -1, None, []
for ep in range(a.epochs):
    model.train(); perm = np.random.permutation(len(trx)); t0 = time.time(); tot = 0; corr = 0
    for i in range(0, len(perm), a.bs):
        ix = perm[i:i + a.bs]
        b = tok([trx[j] for j in ix], padding=True, truncation=True, max_length=a.max_len, return_tensors="pt").to(dev)
        out = model(**b).logits; loss = lossf(out, torch.tensor(ytr[ix], device=dev)); corr += int((out.argmax(1).cpu().numpy() == ytr[ix]).sum())
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(); tot += loss.item() * len(ix)
    model.eval(); m = yva >= 0
    vz_ = predict_logits(model, tok, [vax[j] for j in np.where(m)[0]], device=dev, max_len=a.max_len); vacc = float((vz_.argmax(1) == yva[m]).mean())
    vloss = float(-(vz_ - np.log(np.exp(vz_ - vz_.max(1, keepdims=True)).sum(1, keepdims=True)) - vz_.max(1, keepdims=True))[np.arange(m.sum()), yva[m]].mean())
    log.append(dict(epoch=ep + 1, train_loss=tot / len(trx), train_acc=corr / len(trx), val_loss=vloss, val_acc=vacc, sec=time.time() - t0)); print(log[-1], flush=True)
    if vacc > best: best, best_state = vacc, copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
model.load_state_dict(best_state); model.eval()
vz = predict_logits(model, tok, vax, device=dev, max_len=a.max_len); tz = predict_logits(model, tok, tex, device=dev, max_len=a.max_len)
np.savez(f"{a.out_dir}/logits.npz", val_logits=vz, val_y=yva, test_logits=tz, test_y=yte, labels=labels)
model.cpu().save_pretrained(f"{a.out_dir}/model"); tok.save_pretrained(f"{a.out_dir}/model")
json.dump(dict(args=vars(a), labels=labels, log=log, best_val_acc=best, params=int(sum(p.numel() for p in model.parameters())), train_time_s=float(sum(l['sec'] for l in log)), device=torch.cuda.get_device_name(0) if dev == 'cuda' else dev), open(f"{a.out_dir}/train_log.json", "w"), indent=1)
print("done. best val acc", best)
