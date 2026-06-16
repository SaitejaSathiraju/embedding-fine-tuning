"""
Fine-Tuning nomic-embed-text-v1.5 on GovIntel Legal Triplets
=============================================================

WHAT IS EMBEDDING FINE-TUNING?
--------------------------------
A base embedding model (nomic-embed-text) was trained on billions of general
internet sentences. It knows that "dog" and "puppy" are similar, but it has
NO IDEA that:
  "What does Section 109 of BSA provide?"
  should be CLOSE to the actual text of Section 109,
  and FAR from Section 451 (house trespass).

Fine-tuning teaches the model THIS domain-specific geometry.
After training, your query embeddings will cluster near the right legal sections.
This directly improves RAG retrieval accuracy.

HOW TRIPLET LOSS WORKS (the math, simply):
-------------------------------------------
For each triplet (anchor A, positive P, negative N):

  - Compute cosine distance:  d(A, P)  and  d(A, N)
  - Loss = max(0,  d(A,P) - d(A,N) + margin)

  If d(A,P) < d(A,N) - margin  ->  loss = 0  (already good, no update needed)
  If d(A,P) > d(A,N) - margin  ->  loss > 0  (wrong! push P closer, push N farther)

  The model backpropagates this error and adjusts its weights.

YOUR DATA ADVANTAGE:
---------------------
Your negatives are HARD negatives — wrong but legally confusingly similar sections
(e.g., Theft vs Robbery vs Extortion). A generic model would confuse these.
TripletLoss will specifically learn to separate them.

NOTE: This uses the MODERN SentenceTransformerTrainer API (not the legacy
model.fit()), which is far faster and avoids the Windows DataLoader stalls.
"""

import json
import random
from datetime import datetime

import torch
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer import losses
from sentence_transformers.sentence_transformer.evaluation import TripletEvaluator
from sentence_transformers.sentence_transformer.training_args import BatchSamplers

# ─── CONFIG ───────────────────────────────────────────────────────────────────

DATASET_PATH  = r"C:\Users\User1\Downloads\bns dataset\2\train_finetune_govintl.jsonl"
BASE_MODEL    = r"C:\Users\User1\Downloads\bns dataset\nomic-embed-text-v1.5-base"
OUTPUT_DIR    = r"C:\Users\User1\Downloads\bns dataset\fine_tuned_model"
EPOCHS        = 5        # more passes = more refinement; load_best_model handles overfitting
BATCH_SIZE    = 16       # fp32 triplet holds 3 forward passes' activations at once
MAX_SEQ_LEN   = 512      # attention mem scales with seq^2; 512 covers p99 (460), minimal truncation
WARMUP_RATIO  = 0.1      # 10% of steps used for warmup
MARGIN        = 0.5      # TripletLoss margin — how far apart negatives must be
LR            = 2e-5     # small LR to avoid catastrophic forgetting
EVAL_SPLIT    = 0.05     # 5% held out for evaluation
SEED          = 42

# ─── SETUP ────────────────────────────────────────────────────────────────────

random.seed(SEED)
torch.manual_seed(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n{'='*60}")
print(f"  Device      : {device}")
if device == "cuda":
    print(f"  GPU         : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM        : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"  Base model  : {BASE_MODEL}")
print(f"  Output      : {OUTPUT_DIR}")
print(f"{'='*60}\n")

# ─── LOAD DATASET ─────────────────────────────────────────────────────────────
# The modern API wants a datasets.Dataset with named columns. The column ORDER
# matters for TripletLoss: (anchor, positive, negative).
# The texts already carry nomic's required prefixes:
#   "search_query: ..."     -> for queries
#   "search_document: ..."  -> for documents

print("Loading dataset...")
anchors, positives, negatives = [], [], []
with open(DATASET_PATH, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        anchors.append(item["anchor"])
        positives.append(item["positive"])
        negatives.append(item["negative"])

full_ds = Dataset.from_dict({
    "anchor":   anchors,
    "positive": positives,
    "negative": negatives,
})
print(f"Loaded {len(full_ds)} triplets")

# Split into train / eval
split = full_ds.train_test_split(test_size=EVAL_SPLIT, seed=SEED)
train_ds = split["train"]
eval_ds  = split["test"]
print(f"Train: {len(train_ds)}  |  Eval: {len(eval_ds)}")

# ─── LOAD MODEL ───────────────────────────────────────────────────────────────
# trust_remote_code=True is required because nomic uses custom pooling logic.

print("\nLoading base model...")
model = SentenceTransformer(BASE_MODEL, trust_remote_code=True, device=device)
model.max_seq_length = MAX_SEQ_LEN   # cap to keep attention memory bounded
print(f"Model loaded. Embedding dim: {model.get_embedding_dimension()}  |  max_seq_len: {model.max_seq_length}")

# ─── LOSS FUNCTION ─────────────────────────────────────────────────────────────
# TripletLoss with cosine distance. margin=0.5 means the anchor must be at least
# 0.5 cosine-distance units closer to the positive than to the negative.

train_loss = losses.TripletLoss(
    model=model,
    distance_metric=losses.TripletDistanceMetric.COSINE,
    triplet_margin=MARGIN,
)

# ─── EVALUATOR ────────────────────────────────────────────────────────────────
# After each epoch we measure: for each (A, P, N), is d(A,P) < d(A,N)?
#   1.0 = model always ranks the right section above the wrong one
#   0.5 = random (learned nothing)

evaluator = TripletEvaluator(
    anchors=eval_ds["anchor"],
    positives=eval_ds["positive"],
    negatives=eval_ds["negative"],
    name="govintl_eval",
)

# ─── BASELINE SCORE ───────────────────────────────────────────────────────────
print("\nBaseline score (before fine-tuning):")
baseline_result = evaluator(model)
baseline = baseline_result if isinstance(baseline_result, float) else list(baseline_result.values())[0]
print(f"  Triplet accuracy: {baseline:.4f}  (how often base model ranks right section above wrong one)")

# ─── TRAINING ARGUMENTS ────────────────────────────────────────────────────────
# dataloader_num_workers=0 is REQUIRED on Windows — worker processes re-import
# everything and stall. fp16=True gives the speed/memory win on the RTX 5090.

args = SentenceTransformerTrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LR,
    warmup_ratio=WARMUP_RATIO,
    fp16=False,                      # mixed-precision autocast crashes nomic's custom kernels on sm_120
    bf16=False,                      # -> train in fp32; eval already proved fp32 works on this GPU
    dataloader_num_workers=0,        # MUST be 0 on Windows
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    eval_strategy="epoch",           # evaluate after every epoch
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,     # keep the best checkpoint, not the last
    metric_for_best_model="eval_govintl_eval_cosine_accuracy",
    greater_is_better=True,
    logging_steps=10,
    report_to=[],                    # no wandb/tensorboard
    seed=SEED,
)

# ─── TRAINER ──────────────────────────────────────────────────────────────────
trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    loss=train_loss,
    evaluator=evaluator,
)

print(f"\nStarting fine-tuning at {datetime.now().strftime('%H:%M:%S')}...")
print("Each epoch should take well under a minute on the RTX 5090.\n")

trainer.train()

print(f"\nFinished at {datetime.now().strftime('%H:%M:%S')}")

# Save the final (best) model explicitly to OUTPUT_DIR
model.save_pretrained(OUTPUT_DIR)

# ─── FINAL EVALUATION ─────────────────────────────────────────────────────────
print("\nFinal evaluation with best model:")
final_result = evaluator(model)
final_score = final_result if isinstance(final_result, float) else list(final_result.values())[0]

print(f"\n{'='*60}")
print(f"  RESULTS SUMMARY")
print(f"{'='*60}")
print(f"  Baseline triplet accuracy : {baseline:.4f}")
print(f"  Fine-tuned accuracy       : {final_score:.4f}")
print(f"  Improvement               : +{(final_score - baseline):.4f}")
print(f"  Model saved to            : {OUTPUT_DIR}")
print(f"{'='*60}\n")

# ─── QUICK RAG SMOKE TEST ─────────────────────────────────────────────────────
# Encode 5 sample documents + 3 queries, retrieve the top match for each query.
# This simulates your actual RAG retrieval step.

print("RAG Smoke Test — retrieving best matching section for sample queries:\n")

sample_docs = [
    "search_document: Section 109 of the Bharatiya Sakshya Adhiniyam 2023 — Burden of proving fact especially within knowledge: When any fact is especially within the knowledge of any person, the burden of proving that fact is upon him.",
    "search_document: Section 101 of the Bharatiya Nyaya Sanhita 2023 — Murder: Culpable homicide is murder if the act is done with the intention of causing death.",
    "search_document: Section 46 of the Bharatiya Nagarik Suraksha Sanhita 2023 — No unnecessary restraint: The person arrested shall not be subjected to more restraint than is necessary to prevent his escape.",
    "search_document: Section 474 of the Indian Penal Code 1860 — Having possession of forged document knowing it to be forged and intending to use it as genuine.",
    "search_document: Section 164 of the Bharatiya Nyaya Sanhita 2023 — Harbouring deserter: Whoever knowing that a soldier has deserted, harbours such officer shall be punished.",
]

sample_queries = [
    "search_query: Who bears the burden of proof when a fact is within someone's personal knowledge?",
    "search_query: What constitutes murder under the new criminal code?",
    "search_query: Can a person arrested be physically restrained beyond what is necessary?",
]

doc_embeddings   = model.encode(sample_docs,    convert_to_tensor=True)
query_embeddings = model.encode(sample_queries, convert_to_tensor=True)

from sentence_transformers import util
scores = util.cos_sim(query_embeddings, doc_embeddings)

for i, query in enumerate(sample_queries):
    best_idx = scores[i].argmax().item()
    print(f"Query : {query[14:]}")          # strip "search_query: "
    print(f"Match : {sample_docs[best_idx][17:120]}...")  # strip "search_document: "
    print(f"Score : {scores[i][best_idx]:.4f}\n")

print("Done! Your fine-tuned model is ready for RAG.")
print(f"Load it with: SentenceTransformer(r'{OUTPUT_DIR}', trust_remote_code=True)")
