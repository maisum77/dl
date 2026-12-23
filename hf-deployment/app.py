"""Gradio demo: 13-class Linux OS-command intent classifier (Model B, seed 44).

Recovered from the CS455 CCP notebook and training artifacts:
- Checkpoint: DistilBERT fine-tuned on data/model_b (max_len=128).
- Labels: the 13 in-scope intents in the order stored in runs/B/seed44/train_log.json
  and runs/B/seed44/model/config.json.
- OOS check: E3 energy score (common.py: energy_score = -logsumexp(logits);
  higher = more out-of-scope, reject when score >= tau). tau was selected on the
  validation split to maximise OOS F1, exactly as common.run_e123 does.
"""

from pathlib import Path

try:  # ZeroGPU requires `spaces` to be imported before torch initializes CUDA.
    import spaces  # noqa: F401
except ImportError:  # local runs without the Spaces runtime
    spaces = None

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path(__file__).resolve().parent
MAX_LEN = 128

# Recovered from runs/B/seed44/logits.npz with common.run_e123 (validation split):
# E3 energy tau = -4.304030895233154 (val OOS-F1 0.5433; test AUROC 0.8989, test OOS-F1 0.5000).
OOS_TAU = -4.304030895233154

# This small model runs fine on CPU. On ZeroGPU, CUDA access requires @spaces.GPU,
# so keep inference on CPU to avoid ZeroGPU's CUDA-emulation guard.
DEVICE = torch.device("cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE).eval()

ID2LABEL = {int(i): label for i, label in model.config.id2label.items()}
LABEL2ID = {label: int(i) for label, i in model.config.label2id.items()}
assert sorted(ID2LABEL) == list(range(13)), f"expected 13 labels, got {ID2LABEL}"
assert all(LABEL2ID[label] == i for i, label in ID2LABEL.items()), "id2label/label2id mismatch"


@torch.inference_mode()
def predict(text: str):
    """Return (top-3 label scores, human-readable detail) for one request."""
    text = (text or "").strip()
    if not text:
        return {}, "Enter a Linux command or a natural-language request."

    encoded = tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    batch = {k: v.to(DEVICE) for k, v in encoded.items() if k in ("input_ids", "attention_mask")}
    logits = model(**batch).logits[0].float()

    probs = torch.softmax(logits, dim=-1)
    order = torch.argsort(probs, descending=True)
    top_id = int(order[0])
    top_label = ID2LABEL[top_id]
    confidence = float(probs[top_id])
    energy = float(-torch.logsumexp(logits, dim=-1))

    scores = {ID2LABEL[int(i)]: float(probs[i]) for i in order[:3]}
    detail = (
        f"**Predicted intent:** `{top_label}`  \n"
        f"**Confidence:** {confidence:.1%}  \n"
        f"**OOS energy:** {energy:.3f} (threshold tau = {OOS_TAU:.3f})"
    )
    if energy >= OOS_TAU:
        detail += (
            "\n\n**Out-of-scope warning:** the energy score is above the "
            "validation-calibrated threshold, so this request may not be a "
            "supported Linux OS command. OOS detection is heuristic "
            "(validation OOS-F1 0.54), not a guarantee."
        )
    else:
        detail += "\n\nEnergy is below the OOS threshold."
    return scores, detail


EXAMPLES = [
    ["list all files in the current directory including hidden ones"],
    ["find every python file modified in the last day"],
    ["compress the logs folder into logs.tar.gz"],
    ["kill the process with PID 4242"],
    ["show memory usage of running processes"],
    ["replace all tabs with spaces in notes.txt"],
    ["search for TODO in all source files"],
    ["what is the weather in Lahore today"],
]


def build_demo():
    import gradio as gr

    with gr.Blocks(title="Linux Command Intent Classifier") as demo:
        gr.Markdown(
            "# Linux Command Intent Classifier\n"
            "DistilBERT fine-tuned on an audited Linux OS-command dataset. "
            "It predicts one of 13 supported intents and shows the softmax confidence."
        )
        with gr.Row():
            with gr.Column(scale=3):
                textbox = gr.Textbox(
                    label="Command or request",
                    placeholder="e.g. find all .log files older than 7 days",
                    lines=3,
                )
                button = gr.Button("Classify", variant="primary")
            with gr.Column(scale=2):
                label_out = gr.Label(num_top_classes=3, label="Intent probabilities")
                detail_out = gr.Markdown()
        gr.Examples(examples=EXAMPLES, inputs=textbox)
        button.click(predict, inputs=[textbox], outputs=[label_out, detail_out])
        textbox.submit(predict, inputs=[textbox], outputs=[label_out, detail_out])
    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch()
