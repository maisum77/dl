"""Model A data: CLINC150 'full' -> data/model_a/{train,val,test}.csv (text,label). OOS train dropped."""
import json, os, urllib.request, pandas as pd
URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
os.makedirs("data/clinc", exist_ok=True); os.makedirs("data/model_a", exist_ok=True)
raw = "data/clinc/data_full.json"
if not os.path.exists(raw): urllib.request.urlretrieve(URL, raw)
d = json.load(open(raw))
def df(*keys): return pd.DataFrame([r for k in keys for r in d[k]], columns=["text", "label"])
df("train").to_csv("data/model_a/train.csv", index=False)            # 15,000 in-scope only
df("val", "oos_val").to_csv("data/model_a/val.csv", index=False)     # 3,000 + 100 OOS
df("test", "oos_test").to_csv("data/model_a/test.csv", index=False)  # 4,500 + 1,000 OOS
for s in ["train", "val", "test"]:
    x = pd.read_csv(f"data/model_a/{s}.csv"); print(s, len(x), "oos:", (x.label == "oos").sum())
