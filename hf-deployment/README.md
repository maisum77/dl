---
title: Intent Detection And Out Of Scoop Classification
emoji: 🏃
colorFrom: red
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: '3.12'
app_file: app.py
pinned: false
short_description: it check the intent of the user and then if it is OOS
---

# Linux Command Intent Classifier

DistilBERT (`distilbert-base-uncased`, 66.96M parameters) fine-tuned on an audited
Linux OS-command dataset. Given a shell command or a natural-language request, it
predicts one of **13 supported intents** and shows the softmax confidence. An
energy-based heuristic can additionally warn that a request looks out of scope.

## Selected checkpoint

**Model B, seed 44** (`runs/B/seed44/model`), chosen from the actual validation
metrics, not by seed number:

| Seed | Best val accuracy | Val macro-F1 | Val OOS AUROC (E3) | Test macro-F1 |
|---|---|---|---|---|
| 42 | 0.8318 | 0.7918 | 0.8620 | 0.8005 |
| 43 | 0.8314 | 0.7911 | 0.8787 | 0.7989 |
| **44** | **0.8352** | **0.8105** | **0.9213** | **0.8025** |

Seed 44 has the best validation accuracy, validation macro-F1, and validation
OOS AUROC (the epoch-3 checkpoint; validation loss 0.5777). Test accuracy is
0.8446, test macro-F1 0.8025.

Training recipe: 4 epochs, lr 5e-5, batch size 32, max length 128, class-weighted
cross-entropy, 13,191 training examples.

## Label mapping

Recovered from `runs/B/seed44/train_log.json`, `runs/B/seed44/logits.npz`, and
`runs/B/seed44/model/config.json` (all agree). The order is the alphabetical
order of the in-scope intents produced by `sorted(set(train_labels))` in
`train_distilbert.py`.

| id | label |
|---|---|
| 0 | archive.compress |
| 1 | fs.copy_move |
| 2 | fs.create |
| 3 | fs.delete |
| 4 | fs.list |
| 5 | fs.permissions |
| 6 | fs.search |
| 7 | fs.usage |
| 8 | proc.kill |
| 9 | proc.metrics |
| 10 | text.search |
| 11 | text.transform |
| 12 | text.view |

`config.json` already contains the correct `id2label` and `label2id` mappings;
they are the inverse of each other and match the training log.

## Out-of-scope (OOS) behaviour

The model always outputs one of the 13 known classes; there is no 14th "OOS"
class. The notebook's OOS logic is E1 raw MSP, E2 temperature-scaled MSP, and E3
energy (`common.py`). This Space implements **E3 energy** because its method and
threshold are recoverable for the selected checkpoint:

- score = `-logsumexp(logits)` (higher means more out-of-scope)
- threshold `tau = -4.304030895233154`, selected on the validation split to
  maximise OOS F1 (`common.select_threshold`, exactly as `common.run_e123`)
- validation OOS-F1 0.5433; test AUROC 0.8989, test OOS-F1 0.5000

This is a **heuristic warning, not verified production-grade OOS detection**. It
was calibrated on a validation set that mixes unsupported-command OOS examples
with hand-written general requests. Treat the intent prediction as the primary
output and the warning as advisory.

## Files

```
app.py                 # Gradio app (lazy gradio import; inference core is testable)
requirements.txt
README.md
config.json            # copied from runs/B/seed44/model
model.safetensors      # copied from runs/B/seed44/model
tokenizer.json         # copied from runs/B/seed44/model
tokenizer_config.json  # copied from runs/B/seed44/model
```

The original checkpoints under `runs/` were not modified.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open the local URL printed by Gradio (default `http://127.0.0.1:7860`).

## Updating this Space

This Space is `maisum77/Intent_detection_and_Out_Of_Scoop_classification`.

```bash
hf auth login
hf upload maisum77/Intent_detection_and_Out_Of_Scoop_classification hf-deployment --type space
```

The Space installs `requirements.txt`, starts `app.py`, and loads the
~268 MB `model.safetensors` from the repo at startup.

## Limitations

- 13 intents only; unsupported requests are still forced into one of them.
- Confidence is raw softmax and is not calibrated.
- Trained on Linux/Bash commands; other shells and OSes are out of distribution.
- The OOS warning has modest F1 and should not gate destructive actions by itself.
