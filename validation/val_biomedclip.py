"""BiomedCLIP Rust port vs open_clip.

usage: python val_biomedclip.py <fxcli> <workdir> <model_dir>

model_dir: a download of microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224
(open_clip_config.json, open_clip_pytorch_model.bin, tokenizer.json, vocab.txt, ...).
Compares tokenizer ids (exact), normalised image and text embeddings and
zero-shot softmax probabilities on brain-MRI-like test images.
"""
import json
import os
import subprocess
import sys

import numpy as np
import open_clip
import torch

fxcli, work, model_dir = sys.argv[1:4]
os.makedirs(work, exist_ok=True)
model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                                                             pretrained=os.path.join(model_dir, "open_clip_pytorch_model.bin"))
model.eval()
tok = open_clip.get_tokenizer("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")

texts = [
    "a T1-weighted brain MRI with no abnormality",
    "a brain MRI showing a tumor",
    "Brain tumor!!  with  Edema (left-sided), 3.5mm",
    "Ünïcode café hyperintensities; multiple sclerosis",
    "atrophy",
    "",
    "word " * 300,
]
ids = tok(texts, context_length=256).numpy()
ids_list = [[int(t) for t in r if t != 0] for r in ids]  # strip [PAD] (id 0)

# test images: smooth patterns plus a disc ("brain") with a bright blob, normalised with the model's mean/std
B = 4
rng = np.random.default_rng(0)
yy, xx = np.mgrid[0:224, 0:224] / 224.0
imgs = []
for b in range(B):
    g = 0.5 + 0.4 * np.sin(2 * np.pi * (rng.uniform(1, 3) * xx + rng.uniform(1, 3) * yy))
    g *= ((xx - 0.5) ** 2 + (yy - 0.5) ** 2 < 0.16)
    cx, cy = rng.uniform(0.3, 0.7, 2)
    g = np.maximum(g, ((xx - cx) ** 2 + (yy - cy) ** 2 < 0.004) * 1.0)
    imgs.append(np.stack([g, g, g]))
raw = np.stack(imgs).astype(np.float32)
mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]
pix = ((raw - mean) / std).astype(np.float32)
pix.tofile(os.path.join(work, "pix.f32"))
json.dump(texts, open(os.path.join(work, "texts.json"), "w"))

with torch.no_grad():
    ie = model.encode_image(torch.from_numpy(pix), normalize=True).numpy()
    te = model.encode_text(torch.from_numpy(ids), normalize=True).numpy()
    s = model.logit_scale.exp().item()
ref_p = torch.softmax(torch.from_numpy(ie @ te.T * s), dim=1).numpy()

pre = os.path.join(work, "rs")
subprocess.run([fxcli, "biomedclip", os.path.join(model_dir, "open_clip_pytorch_model.bin"), os.path.join(model_dir, "tokenizer.json"),
                os.path.join(work, "pix.f32"), str(B), os.path.join(work, "texts.json"), pre], check=True)
rids = json.load(open(pre + "_ids.json"))
img = np.fromfile(pre + "_img.f32", dtype=np.float32).reshape(ie.shape)
txt = np.fromfile(pre + "_txt.f32", dtype=np.float32).reshape(te.shape)
e = np.exp(img @ txt.T * s)
p = e / e.sum(1, keepdims=True)
res = dict(
    ids_equal=rids == ids_list,
    img_maxabs=float(np.abs(img - ie).max()),
    txt_maxabs=float(np.abs(txt - te).max()),
    prob_maxabs=float(np.abs(p - ref_p).max()),
)
for a, r, t in zip(rids, ids_list, texts):
    if a != r:
        print("token mismatch:", repr(t[:40]), a[:20], r[:20])
print(json.dumps(res, indent=1))
