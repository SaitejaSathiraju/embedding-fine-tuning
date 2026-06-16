"""
Verify which saved artifact actually holds the fine-tuned weights.
Reproduces the exact eval split (seed=42) and scores each candidate.
"""
import json
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import TripletEvaluator

DATASET_PATH = r"C:\Users\User1\Downloads\bns dataset\2\train_finetune_govintl.jsonl"
BASE         = r"C:\Users\User1\Downloads\bns dataset\nomic-embed-text-v1.5-base"
OUTDIR       = r"C:\Users\User1\Downloads\bns dataset\fine_tuned_model"
SEED         = 42

# Rebuild the identical eval split
a, p, n = [], [], []
with open(DATASET_PATH, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        it = json.loads(line)
        a.append(it["anchor"]); p.append(it["positive"]); n.append(it["negative"])

ds = Dataset.from_dict({"anchor": a, "positive": p, "negative": n})
eval_ds = ds.train_test_split(test_size=0.05, seed=SEED)["test"]

evaluator = TripletEvaluator(
    anchors=eval_ds["anchor"], positives=eval_ds["positive"],
    negatives=eval_ds["negative"], name="verify",
)

def score(path, label):
    try:
        m = SentenceTransformer(path, trust_remote_code=True, device="cuda")
        r = evaluator(m)
        s = r if isinstance(r, float) else list(r.values())[0]
        print(f"  {label:30s} -> {s:.4f}")
        del m; torch.cuda.empty_cache()
        return s
    except Exception as e:
        print(f"  {label:30s} -> ERROR: {e}")
        return None

print("\nScoring each artifact on the held-out eval split (580 triplets):\n")
score(BASE,                                  "base (untrained, expect ~0.9552)")
score(OUTDIR,                                "fine_tuned_model (top-level)")
score(OUTDIR + r"\checkpoint-688",           "checkpoint-688  (epoch 1)")
score(OUTDIR + r"\checkpoint-3440",          "checkpoint-3440 (epoch 5)")
print("\nThe artifact scoring ~0.998 is your real fine-tuned model.\n")
