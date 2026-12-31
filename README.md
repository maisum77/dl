# Intent Classification and Out-of-Scope Detection for a Local OS Assistant

CS455 Deep Learning Lab (CS455L) semester project · NASTP Institute of Information Technology · Fall 2026

Team (BSCS): **Maisum Abbas** (F2024CS023, leader) · **Muhammad Aon Raffay** (F2024CS005) · **Muhammad Umair Nadeem** (F2024CS043) · **Qasim Shakeel** (F2024CS027)
Instructor: Lec. M. Haseeb

**Live demo (Gradio on HF Spaces):** https://huggingface.co/spaces/maisum77/Intent_detection_and_Out_Of_Scoop_classification

## 1. Problem

A local operating-system assistant must map a free-form request ("find every log file older than seven days") onto a small set of executable intents, and must recognise when a request is **out of scope (OOS)** so it can ask for clarification instead of confidently running the wrong command. We study both problems on two datasets: the public **CLINC150** benchmark (Task A) and an **audited Linux command dataset** with 13 intents (Task B).

## 2. Datasets (sources and licences)

| | Task A: CLINC150 | Task B: Linux commands |
|---|---|---|
| Source | `clinc/oos-eval` GitHub / UCI ML Repository (`data_full.json`) | `sumit-s-nair/command-dataset` on Hugging Face (built from NL2Bash and NL2SH-ALFA) |
| Licence | CC BY 4.0 | MIT (source corpora also MIT) |
| In-scope classes | 150 intents | 13 intents (derived from the reference command via `shlex` parsing, never from the instruction text) |
| Splits | 15,000 train / 3,100 val (100 OOS) / 5,500 test (1,000 OOS) | 13,191 train / 2,840 val (206 OOS) / 2,829 test (185 OOS) |
| OOS in training | none (OOS never trained on) | none (unsupported-tool commands + general-domain requests, val/test only) |

Preprocessing for Task B keeps Linux/Bash rows with passing span audits only, removes duplicates and cross-split near-duplicates (TF-IDF cosine ≥ 0.90), drops instructions whose commands disagree on a label, and removes intents with < 40 training examples. Reasons for each step are documented in `prepare_model_b.py` and in the report (Section III).

## 3. Results (test splits)

**Task A (CLINC150).** Mean ± std over seeds 42/43/44 where applicable.

| Model | Accuracy | Macro-F1 | Energy AUROC | ECE (E2) | Size (MB) |
|---|---|---|---|---|---|
| TF-IDF + LogReg (reference) | 0.9098 | 0.9091 | 0.9082 | 0.0185 | — |
| ANN (fastText-style, Keras) | 0.9027 ± 0.0028 | 0.9022 ± 0.0031 | 0.9114 ± 0.0028 | 0.0166 ± 0.0020 | 8.6 |
| CNN Conv1D (Keras) | 0.9091 ± 0.0012 | 0.9091 ± 0.0012 | 0.9148 ± 0.0027 | 0.0139 ± 0.0006 | 8.6 |
| BiLSTM (Keras) | 0.8819 ± 0.0037 | 0.8811 ± 0.0038 | 0.8598 ± 0.0029 | 0.0177 ± 0.0006 | 11.2 |
| **DistilBERT FP32** | **0.9581 ± 0.0012** | **0.9578 ± 0.0012** | **0.9692 ± 0.0010** | 0.0077 ± 0.0010 | 255.9 |
| DistilBERT INT8 (dynamic) | 0.9551 | 0.9547 | 0.9651 | 0.0082 | 132.4 |

**Task B (Linux commands).** Deployed checkpoint = DistilBERT **seed 44**, selected on validation metrics only.

| Model | Accuracy | Macro-F1 | Energy AUROC | E2 ECE |
|---|---|---|---|---|
| TF-IDF + LogReg | 0.8411 | 0.7952 | **0.9100** | 0.0326 |
| ANN (fastText-style) | 0.6979 ± 0.0031 | 0.3853 ± 0.0070 | 0.8157 ± 0.0085 | 0.1313 ± 0.0029 |
| CNN Conv1D | 0.8425 ± 0.0009 | 0.7855 ± 0.0030 | 0.8346 ± 0.0124 | 0.0255 ± 0.0066 |
| BiLSTM | 0.8134 ± 0.0027 | 0.7461 ± 0.0218 | 0.8004 ± 0.0092 | 0.0220 ± 0.0042 |
| **DistilBERT FP32 (deployed seed 44)** | **0.8446** | **0.8025** | 0.899 | 0.028 |

**Honest summary of targets** (accuracy ≥ 0.95, AUROC ≥ 0.95, ECE ≤ 0.02, p50 ≤ 50 ms, size ≤ 150 MB):
- Task A: DistilBERT meets accuracy, AUROC, ECE and latency targets; the size target is met only by INT8.
- Task B: **no model reaches 0.95 accuracy** (best 0.8446). Only the latency target is met in FP32 (p50 6.29 ms); the size target only with INT8 (132.3 MB) — but dynamic INT8 is ~48× **slower** on CPU at batch 1 (301.5 ms p50), so the Space serves FP32.
- OOS: the energy score is the best ranker (AUROC 0.899 on Task B) but OOS-F1 at the validation-selected threshold τ = −4.3040 is only 0.50, so the app shows an **advisory warning**, never a hard rejection.

## 4. Repository layout

```
F2024CS023_CCP_CS455.ipynb   end-to-end pipeline notebook (writes the scripts below, trains all
                             candidates, runs experiments E1–E4, collects results and figures)
EDA.ipynb                    exploratory data analysis + Week-2 baselines
prepare_clinc.py             CLINC150 -> data/model_a/{train,val,test}.csv
prepare_model_b.py           command-dataset -> data/model_b/{train,val,test}.csv (13 intents)
baseline_logits.py           TF-IDF + LogReg reference -> logits npz (same E1–E3 protocol)
ccp_keras.py                 Keras Sequential candidates: ANN / CNN / BiLSTM  (train + CPU bench)
train_distilbert.py          DistilBERT fine-tuning (per seed) -> runs/<task>/seed<nn>/
common.py                    metrics + OOS experiments E1 (MSP), E2 (temperature), E3 (energy)
run_experiments.py           E1–E3 from saved logits, mean ± std over seeds
quantize_benchmark.py        E4: dynamic INT8 + FP32-vs-INT8 CPU latency/size/RAM benchmark
ccp_collect.py               merge all candidates -> ccp_results.json + comparison figures
model_io.py                  model loading (FP32/INT8) + batched logits
data/                        prepared splits (model_a, model_b) + CLINC150 raw json
command-dataset/             raw instruction/command jsonl (Linux+Bash rows used)
ccp/                         Keras checkpoints + logits per seed, per task
runs/                        DistilBERT artifacts per seed (train_log.json, logits.npz, tokenizer)
results/                     E1–E3 result json/markdown per family
outputs/, ccp_figs/          EDA figures, learning curves, comparison figures
paper/                       report PDF + figure generation script
hf-deployment/               Gradio app (app.py), its pinned requirements.txt, model card
error_analysis.md            5 failure cases of the deployed model + energy-gate statistics
```

## 5. Setup

- Python 3.14 (developed on macOS/Apple Silicon; DistilBERT trained on MPS, all latency benchmarks on CPU, 1 thread). Keras candidates run on TensorFlow.
- Install dependencies:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 6. How to run

**Full pipeline (one notebook, top to bottom):** open `F2024CS023_CCP_CS455.ipynb` and run all cells. It writes the pipeline scripts to disk, prepares both datasets, trains every candidate over seeds 42/43/44, runs experiments E1–E4, and writes `ccp_results.json` plus the comparison figures. Useful environment switches: `QUICK=1` (subsampled smoke test), `RUN_MODEL_B=1` (Linux task, on by default), `SEEDS`, `KSEEDS`, `EPOCHS`, `BENCH_REPS`.

**Individual steps** (each script documents its arguments with `--help`):

```bash
python prepare_clinc.py                                   # Task A data (auto-downloads CLINC150)
python baseline_logits.py --data_dir data/model_a --out results/A/logits_logreg.npz
python ccp_keras.py --mode train --data_dir data/model_a --out_dir ccp/A --seeds 42 43 44
python train_distilbert.py --data_dir data/model_a --out_dir runs/A/seed42 --seed 42
python train_distilbert.py --data_dir data/model_b --out_dir runs/B/seed44 --seed 44 --class_weight
python run_experiments.py --logits runs/A/seed42/logits.npz runs/A/seed43/logits.npz runs/A/seed44/logits.npz --out_dir results/A/distilbert
python quantize_benchmark.py --model_dir runs/B/seed42/model --data_dir data/model_b
python ccp_collect.py                                     # final merged results + figures
```

**Demo app.** The deployed checkpoint (Model B, seed 44) is served at the Space above. Model weights are intentionally **not** in this repository (`*.safetensors` is git-ignored; the FP32 checkpoint is 268 MB, above the 50 MB repo limit). To run the app locally, download the weights from the Space and run:

```bash
pip install -U huggingface_hub
hf download maisum77/Intent_detection_and_Out_Of_Scoop_classification \
   model.safetensors config.json tokenizer.json tokenizer_config.json --local-dir hf-deployment
pip install -r hf-deployment/requirements.txt
python hf-deployment/app.py
```

The app predicts one of the 13 intents, shows the top-3 softmax confidences, and compares the energy score with the validation-selected threshold τ = −4.3040. The OOS warning is **advisory**: the model has no 14th "OOS" output, and a confident in-scope mistake (e.g. `fs.delete` instead of `fs.list`) will pass the energy gate.

## 7. Method summary

- All models are trained on in-scope training data only; OOS examples appear only in validation/test.
- OOS scores compared on identical checkpoints: E1 raw MSP, E2 temperature-scaled MSP (T fitted on validation logits), E3 energy (−log-sum-exp of logits). Thresholds are selected **on validation** to maximise OOS-F1 and applied unchanged to test.
- E4 applies dynamic INT8 quantisation to the linear layers and re-benchmarks size/latency/accuracy/ECE.
- Seeds 42/43/44 everywhere a model is stochastic; the LogReg reference is deterministic (single run).
- Metrics: accuracy, macro-F1, OOS precision/recall/F1, AUROC, FPR@95TPR, ECE (15 bins), coverage and selective risk.

## 8. Limitations (stated honestly)

Task B labels are rule-derived from commands, not human-annotated, so residual label noise remains. The 79.9× class imbalance (50 `proc.kill` vs 3,993 `fs.search` training examples) keeps macro-F1 ≈ 0.80. The validation OOS pool is small (206 examples), so τ is noisy and OOS-F1 0.50 is not sufficient for hard rejection. The Keras candidates and DistilBERT differ in tokenisation and loss weighting, so part of the gap is attributable to the pipeline, not only the architecture. The system is Linux/Bash only and the displayed confidence is uncalibrated in the app.

## 9. Contributions

| Member | Registration ID | Main contributions |
|---|---|---|
| Maisum Abbas | F2024CS023 | |
| Muhammad Aon Raffay | F2024CS005 | |
| Muhammad Umair Nadeem | F2024CS043 | |
| Qasim Shakeel | F2024CS027 | |

*(Fill in each member's actual contributions — data pipeline, training, evaluation, deployment, report — before submitting.)*

## 10. Key references

- Larson et al., "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction," EMNLP-IJCNLP 2019 (CLINC150, CC BY 4.0).
- Lin et al., "NL2Bash," LREC 2018; Westenfelder et al., "LLM-Supported Natural Language to Bash Translation," NAACL 2025 (Task B source corpora).
- Sanh et al., "DistilBERT," NeurIPS EMC² 2019; `distilbert-base-uncased` (Apache 2.0).
- Joulin et al., "Bag of tricks for efficient text classification," EACL 2017 (fastText-style ANN).
- Kim, "Convolutional neural networks for sentence classification," EMNLP 2014.
- Hendrycks & Gimpel, ICLR 2017 (MSP); Guo et al., ICML 2017 (temperature scaling); Liu et al., NeurIPS 2020 (energy score).
- Jacob et al., "Quantization and training of neural networks…," CVPR 2018 (INT8).

Full citations are in the report (`paper/`).
