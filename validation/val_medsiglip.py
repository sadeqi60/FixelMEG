"""MedSigLIP (SigLIP) Rust port vs Hugging Face transformers.

usage: python val_medsiglip.py <fxcli> <workdir> [model_dir]

Without model_dir, a randomly initialised SiglipModel with MedSigLIP's
architecture (448 px, patch 14, so400m towers; `--small` for a 4-layer copy)
is saved and compared: checks the forward pass, not the trained weights.
With model_dir (a download of google/medsiglip-448: config.json,
model.safetensors, tokenizer.json), the real model is compared.

Compares tokenizer ids (exact), normalised image and text embeddings
(max abs and cosine) and zero-shot probabilities, in f32 and f16 storage.
"""
import json
import os
import subprocess
import sys

import numpy as np
import torch
from transformers import AutoTokenizer, SiglipConfig, SiglipModel

fxcli, work = sys.argv[1], sys.argv[2]
model_dir = next((a for a in sys.argv[3:] if not a.startswith("--")), None)
small = "--small" in sys.argv
tok_dir = os.environ.get("SIGLIP_TOK", model_dir)
os.makedirs(work, exist_ok=True)
torch.manual_seed(0)

if model_dir:
    model = SiglipModel.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
    cfg_path = os.path.join(model_dir, "config.json")
    st_path = os.path.join(model_dir, "model.safetensors")
else:
    L = 4 if small else 27
    tower = dict(hidden_size=1152, intermediate_size=4304, num_attention_heads=16, num_hidden_layers=L)
    cfg = SiglipConfig(text_config=dict(tower), vision_config=dict(tower, image_size=448, patch_size=14))
    model = SiglipModel(cfg).eval()
    with torch.no_grad():  # non-trivial values everywhere (default init zeroes biases)
        for n, p in model.named_parameters():
            if n.endswith("bias"):
                p.normal_(0, 0.02)
            elif "norm" in n and n.endswith("weight"):
                p.normal_(1, 0.1)
        model.logit_scale.fill_(np.log(10.0))
        model.logit_bias.fill_(-10.0)
    model.save_pretrained(os.path.join(work, "rand"), safe_serialization=True)
    cfg_path = os.path.join(work, "rand", "config.json")
    st_path = os.path.join(work, "rand", "model.safetensors")

tok = AutoTokenizer.from_pretrained(tok_dir)
texts = [
    "a T1-weighted MRI of a normal brain.",
    "Brain tumor!!  with  Edema",
    "atrophy",
    "an axial MRI slice showing a large lesion in the left hemisphere",
    "Ünïcode café 3.5mm, (white-matter) hyperintensities; multiple sclerosis",
    "",
    "word " * 80,
]
ids = tok(texts, padding="max_length", truncation=True, max_length=64)["input_ids"]

# images: smooth random patterns in [-1, 1]
B = 3
rng = np.random.default_rng(0)
yy, xx = np.mgrid[0:448, 0:448] / 448.0
pix = np.stack([np.stack([np.sin(2 * np.pi * (rng.uniform(1, 4) * xx + rng.uniform(1, 4) * yy + rng.uniform())) for _ in range(3)]) for _ in range(B)]).astype(np.float32)
pix.tofile(os.path.join(work, "pix.f32"))
json.dump(texts, open(os.path.join(work, "texts.json"), "w"))

with torch.no_grad():
    out = model(input_ids=torch.tensor(ids), pixel_values=torch.from_numpy(pix))
ref_img = out.image_embeds.numpy()
ref_txt = out.text_embeds.numpy()
ref_p = torch.sigmoid(out.logits_per_image).numpy()

tokjson = os.path.join(tok_dir, "tokenizer.json")
res = {}
for prec in ["f32", "f16"]:
    pre = os.path.join(work, f"rs_{prec}")
    subprocess.run([fxcli, "siglip", cfg_path, st_path, tokjson, os.path.join(work, "pix.f32"), str(B), os.path.join(work, "texts.json"), pre, prec], check=True)
    rids = json.load(open(pre + "_ids.json"))
    img = np.fromfile(pre + "_img.f32", dtype=np.float32).reshape(ref_img.shape)
    txt = np.fromfile(pre + "_txt.f32", dtype=np.float32).reshape(ref_txt.shape)
    s, b = model.logit_scale.exp().item(), model.logit_bias.item()
    p = 1 / (1 + np.exp(-(img @ txt.T * s + b)))
    res[prec] = dict(
        ids_equal=rids == ids,
        img_maxabs=float(np.abs(img - ref_img).max()),
        img_cos_min=float((img * ref_img).sum(1).min()),
        txt_maxabs=float(np.abs(txt - ref_txt).max()),
        txt_cos_min=float((txt * ref_txt).sum(1).min()),
        prob_maxabs=float(np.abs(p - ref_p).max()),
    )
    if rids != ids:
        for a, r, t in zip(rids, ids, texts):
            if a != r:
                print("token mismatch:", repr(t), a[:20], r[:20])
print(json.dumps(res, indent=1))
