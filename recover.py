"""
Recover the real fine-tuned model from checkpoint-3440.
The trainer saved the 12 transformer layers with a doubled 'encoder.encoder.'
key prefix (a nomic-bert + sentence-transformers serialization quirk). We strip
the extra prefix and write a clean model dir that loads correctly.
"""
import json, os, shutil
import torch
from safetensors.torch import load_file, save_file
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import TripletEvaluator

BASE      = r"C:\Users\User1\Downloads\bns dataset\nomic-embed-text-v1.5-base"
CKPT      = r"C:\Users\User1\Downloads\bns dataset\fine_tuned_model\checkpoint-3440"
FIXED     = r"C:\Users\User1\Downloads\bns dataset\fine_tuned_model_fixed"
DATASET   = r"C:\Users\User1\Downloads\bns dataset\2\train_finetune_govintl.jsonl"

# 1. Remap keys: encoder.encoder.* -> encoder.*
print("Remapping checkpoint weights...")
ck = load_file(os.path.join(CKPT, "model.safetensors"))
base = load_file(os.path.join(BASE, "model.safetensors"))
remapped = {k.replace("encoder.encoder.", "encoder.", 1): v for k, v in ck.items()}

# sanity: remapped keys must exactly match base structure
assert set(remapped.keys()) == set(base.keys()), \
    f"key mismatch after remap: extra={set(remapped)-set(base)}, missing={set(base)-set(remapped)}"
print(f"  OK — {len(remapped)} keys aligned with base structure")

# 2. Build FIXED dir from base config files, then drop in trained weights
if os.path.exists(FIXED):
    shutil.rmtree(FIXED)
os.makedirs(FIXED)
for fn in os.listdir(BASE):
    src = os.path.join(BASE, fn)
    if os.path.isfile(src) and fn != "model.safetensors":
        shutil.copy2(src, os.path.join(FIXED, fn))
    elif os.path.isdir(src):
        shutil.copytree(src, os.path.join(FIXED, fn))
save_file(remapped, os.path.join(FIXED, "model.safetensors"), metadata={"format": "pt"})
print(f"  Wrote recovered model to: {FIXED}")

# 3. Verify on the held-out eval split
print("\nVerifying recovered model...")
a, p, n = [], [], []
with open(DATASET, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            it = json.loads(line); a.append(it["anchor"]); p.append(it["positive"]); n.append(it["negative"])
eval_ds = Dataset.from_dict({"anchor": a, "positive": p, "negative": n}).train_test_split(test_size=0.05, seed=42)["test"]
ev = TripletEvaluator(anchors=eval_ds["anchor"], positives=eval_ds["positive"], negatives=eval_ds["negative"], name="v")

m = SentenceTransformer(FIXED, trust_remote_code=True, device="cuda")
r = ev(m)
s = r if isinstance(r, float) else list(r.values())[0]
print(f"\n  Recovered model triplet accuracy: {s:.4f}")
print("  (baseline was 0.9552; expect ~0.998 if recovery worked)\n")
