"""TF-IDF+LogReg baseline -> logits npz, so it goes through the SAME E1-E3 protocol as DistilBERT."""
import argparse, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from common import read_split, OOS_LABEL
ap = argparse.ArgumentParser(); ap.add_argument("--data_dir", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
(trx, trl), (vax, val), (tex, tel) = [read_split(f"{a.data_dir}/{s}.csv") for s in ["train", "val", "test"]]
labels = sorted(set(trl)); l2i = {l: i for i, l in enumerate(labels)}
enc = lambda ls: np.array([l2i.get(l, -1) for l in ls])
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(trx)
Xtr, Xva, Xte = vec.transform(trx), vec.transform(vax), vec.transform(tex)
ytr, yva, yte = enc(trl), enc(val), enc(tel)
best = None; import time, json
for C in [1, 10, 100]:
    t0 = time.time(); m = LogisticRegression(C=C, max_iter=1000, class_weight=None if "model_a" in a.data_dir else "balanced").fit(Xtr, ytr)
    acc = (m.predict(Xva[yva >= 0]) == yva[yva >= 0]).mean(); print("C", C, "val acc", round(acc, 4))
    if best is None or acc > best[0]: best = (acc, m, C, time.time() - t0)
m = best[1]
json.dump(dict(C=best[2], fit_time_s=best[3], n_features=int(Xtr.shape[1]), params=int(m.coef_.size + m.intercept_.size)), open(a.out.replace('.npz', '_info.json'), 'w'))
np.savez(a.out, val_logits=m.decision_function(Xva), val_y=yva, test_logits=m.decision_function(Xte), test_y=yte, labels=labels)
