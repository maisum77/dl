import os, torch, numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig

def load_model(model_dir, variant="fp32", int8_path=None):
    tok = AutoTokenizer.from_pretrained(model_dir)
    if variant == "fp32":
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    elif variant == "int8" and os.path.exists(os.path.join(model_dir, "int8_full.pt")):
        try:  # whole quantized model: no transient FP32 copy -> honest INT8 RAM numbers
            model = torch.load(os.path.join(model_dir, "int8_full.pt"), weights_only=False)
        except Exception:
            return load_model(model_dir, "int8_rebuild", int8_path)
    else:  # rebuild architecture, apply dynamic quantization, load the quantized weights
        model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(model_dir))
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        model.load_state_dict(torch.load(int8_path or os.path.join(model_dir, "int8_state.pt")))
    return tok, model.eval()

@torch.no_grad()
def predict_logits(model, tok, texts, bs=64, max_len=128, device="cpu"):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        out.append(model(**b).logits.float().cpu().numpy())
    return np.concatenate(out)
