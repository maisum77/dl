"""Model B data: raw command-dataset jsonl (train/val/test) -> data/model_b/{train,val,test}.csv (text,label).
Implements Section 3.2: Linux+Bash only, intent derived from the reference command, unsupported-tool OOS pool (val/test only),
dedupe, leakage filter (TF-IDF cosine >= 0.90), min 40 train examples per intent. Commands are only parsed, never executed."""
import argparse, os, re, shlex, json, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

MAP = {}
def reg(intent, progs):
    for p in progs.split(): MAP[p] = intent
reg("fs.search", "find locate")
reg("fs.list", "ls tree stat dir")
reg("fs.usage", "du df")
reg("fs.copy_move", "cp mv rsync rename")
reg("fs.delete", "rm rmdir shred unlink")
reg("fs.create", "mkdir touch ln mkfifo")
reg("fs.permissions", "chmod chown chgrp chattr setfacl")
reg("archive.compress", "tar zip unzip gzip gunzip bzip2 bunzip2 xz unxz 7z zcat")
reg("text.search", "grep egrep fgrep zgrep ack ag rg")
reg("text.transform", "sed awk sort uniq cut tr paste join tac rev fmt column")
reg("text.view", "cat head tail less more wc nl strings")
reg("proc.metrics", "ps top htop free uptime pgrep vmstat iostat pstree")
reg("proc.kill", "kill killall pkill")
PRIORITY = ["proc.kill", "fs.delete", "archive.compress", "fs.permissions", "fs.copy_move", "fs.create",
            "text.search", "text.transform", "proc.metrics", "fs.usage", "text.view", "fs.list", "fs.search"]
OOS_PROGS = set("""ssh scp sftp ftp curl wget ping traceroute nslookup dig netstat ifconfig ip nc telnet iptables mount umount
 apt apt-get aptitude yum dnf rpm dpkg pacman brew pip pip3 npm yarn gem cargo git svn hg docker docker-compose kubectl
 systemctl service crontab useradd userdel usermod passwd su reboot shutdown halt mkfs fdisk parted make gcc g++ javac java python python3 node""".split())
IGNORE = set("cd export set unset alias source . echo printf true false test [ [[ for while until do done if then else elif fi case esac in read exit return local declare".split())
PREFIX = {"sudo", "nohup", "time", "env", "nice", "command", "builtin", "exec"}
POST = set("sort head tail wc uniq cut tr less more nl tee xargs".split())
XARGS_ARG = {"-I", "-n", "-P", "-d", "-L", "-s", "-E", "-a", "-i"}

def programs(cmd):
    try:
        lx = shlex.shlex(cmd, posix=True, punctuation_chars=True); lx.whitespace_split = True; toks = list(lx)
    except ValueError: toks = re.split(r"\s+", cmd)
    segs, cur = [], []
    for t in toks:
        if t and set(t) <= set("|&;()<>") and t not in (">", ">>", "<"): segs.append(cur); cur = []
        else: cur.append(t)
    segs.append(cur); progs, has_delete = [], False
    for s in segs:
        s = [t for t in s if t]; i = 0
        while i < len(s) and (s[i] in PREFIX or (re.match(r"^[A-Za-z_]\w*=", s[i]))): i += 1
        if i >= len(s): continue
        p = os.path.basename(s[i])
        if p not in IGNORE: progs.append(p)
        if p == "find":
            has_delete |= "-delete" in s
            for j, t in enumerate(s):
                if t in ("-exec", "-execdir", "-ok", "-okdir") and j + 1 < len(s): progs.append(os.path.basename(s[j + 1]))
        if p == "xargs":
            j = i + 1
            while j < len(s) and s[j].startswith("-"): j += 2 if s[j] in XARGS_ARG else 1
            if j < len(s): progs.append(os.path.basename(s[j]))
    return progs, has_delete

def label_of(cmd):
    """returns intent string, 'oos', or None (ambiguous / unmapped -> excluded)"""
    progs, has_delete = programs(cmd)
    if not progs: return None
    if progs[0] in OOS_PROGS: return "oos"
    if progs[0] == "find":
        others = [p for p in progs[1:] if p in MAP and p not in POST]
        if has_delete: return "fs.delete"
        if not others: return "fs.search"
        if set(others) & {"sed", "awk"}: return None
        return min((MAP[p] for p in others), key=PRIORITY.index)
    ints = {MAP[p] for p in progs if p in MAP}
    if has_delete: ints.add("fs.delete")
    return min(ints, key=PRIORITY.index) if ints else None

GENERAL_OOS = """book me a flight to paris|what is the weather in lahore today|write me a poem about cats|tell me a joke|who won the world cup in 2018
play some jazz music|set an alarm for seven am|what is the capital of australia|translate good morning into french|how many calories are in a banana
order a pizza for dinner|what is the meaning of life|recommend a good movie to watch tonight|remind me to call my mother tomorrow|what is the exchange rate for dollars to rupees
how tall is mount everest|send an email to my boss|who is the president of france|what time is it in tokyo|how do i bake a chocolate cake
find me a hotel in london|tell me about the history of rome|what is two plus two|call my sister|turn off the living room lights
how do i lose weight fast|write a cover letter for a marketing job|what is the stock price of apple|book a table for two at an italian restaurant|read me the latest news headlines
give me a workout plan for beginners|what does the word serendipity mean|how far is the moon from earth|plan a three day trip to istanbul|who painted the mona lisa
can you sing me a song|what is the best way to learn spanish|schedule a meeting with the team next friday|how do i get a visa for canada|what are the symptoms of the flu
play my workout playlist|take a photo with the camera|navigate to the nearest gas station|what is my horoscope today|how many people live in china
suggest a name for my new puppy|explain the theory of relativity|what is the score of the cricket match|buy me a ticket to the concert|text john that i will be late
who invented the telephone|what is a good gift for my wife|how do i tie a tie|what is the population of canada|tell me a bedtime story
whats trending on social media|how long should i boil an egg|what is the speed of light|find a cheap flight to dubai|call me an uber to the airport
what should i cook for dinner tonight|can you help me with my homework|what is bitcoin trading at|tell me a fun fact about space|where is the nearest hospital
how do i meditate|what is the tallest building in the world|write a haiku about autumn|order groceries from the supermarket|what language do they speak in brazil""".replace("\n", "|").split("|")

def norm(s): return re.sub(r"\s+", " ", str(s).strip().lower())

def main(a):
    parts = {}
    for s in ["train", "val", "test"]:
        d = pd.read_json(f"{a.raw_dir}/{s}.jsonl", lines=True)
        d = d[(d.os == "linux") & (d.shell == "bash")]
        if s == "train": d = d[d.span_audit == "pass"]          # drop rows the dataset itself flags as needs_review
        d = d.assign(text=d.instruction.map(norm), label=d.command.map(label_of), split=s)
        print(f"{s}: linux+bash {len(d)} | mapped intents {d.label.notna().sum()} | excluded/ambiguous {d.label.isna().sum()}")
        parts[s] = d[d.label.notna()]
    # one label per normalized instruction; drop instructions whose commands disagree
    for s, d in parts.items():
        g = d.groupby("text").label.nunique(); d = d[~d.text.isin(g[g > 1].index)].drop_duplicates("text"); parts[s] = d
    tr = parts["train"]; tr = tr[tr.label != "oos"]                 # OOS never used for training
    cnt = tr.label.value_counts(); keep = cnt[cnt >= a.min_train].index.tolist(); dropped = cnt[cnt < a.min_train].index.tolist()
    tr = tr[tr.label.isin(keep)]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(tr.text); Xtr = vec.transform(tr.text)
    out = {"train": tr}; seen = set(tr.text)
    for s in ["val", "test"]:
        d = parts[s]; d = d[~d.text.isin(seen)]                      # exact cross-split duplicates
        d = d[d.label.isin(keep + ["oos"])]
        mx = np.concatenate([(vec.transform(d.text[i:i + 2000]) @ Xtr.T).max(axis=1).toarray().ravel() for i in range(0, len(d), 2000)])
        n0 = len(d); d = d[mx < a.sim]; print(f"{s}: leakage filter (cos>={a.sim}) removed {n0 - len(d)}"); out[s] = d; seen |= set(d.text)
    rng = np.random.RandomState(0)
    if a.general_oos:
        g = pd.DataFrame({"text": [norm(x) for x in GENERAL_OOS], "label": "oos"}).sample(frac=1, random_state=0)
        h = len(g) // 2
        for s, part in [("val", g.iloc[:h]), ("test", g.iloc[h:])]: out[s] = pd.concat([out[s].assign(oos_kind=np.where(out[s].label == "oos", "command", "")), part.assign(oos_kind="general")])
        print(f"added {len(g)} hand-written general OOS requests ({h} val / {len(g) - h} test)")
    os.makedirs(a.out_dir, exist_ok=True)
    for s, d in out.items(): d[["text", "label"] + (["oos_kind"] if "oos_kind" in d else [])].to_csv(f"{a.out_dir}/{s}.csv", index=False)
    summ = dict(intents=len(keep), dropped_small_intents=dropped, train=len(out["train"]),
                val_in=int((out["val"].label != "oos").sum()), val_oos=int((out["val"].label == "oos").sum()),
                test_in=int((out["test"].label != "oos").sum()), test_oos=int((out["test"].label == "oos").sum()),
                train_per_intent=out["train"].label.value_counts().to_dict())
    json.dump(summ, open(f"{a.out_dir}/summary.json", "w"), indent=1); print(json.dumps({k: v for k, v in summ.items() if k != "train_per_intent"}, indent=1))
    print(out["train"].label.value_counts().to_string())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--raw_dir", default="."); ap.add_argument("--out_dir", default="data/model_b")
    ap.add_argument("--min_train", type=int, default=40); ap.add_argument("--sim", type=float, default=0.90)
    ap.add_argument("--general_oos", action="store_true", help="add hand-written general OOS requests to val/test")
    main(ap.parse_args())
