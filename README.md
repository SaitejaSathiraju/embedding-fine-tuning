# embedding-fine-tuning

Fine-tuning [`nomic-embed-text-v1.5`](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)
on Indian criminal-law triplets (BNS 2023, IPC 1860, BNSS 2023, BSA 2023) to improve
RAG retrieval over legal sections.

## Dataset

`2/train_finetune_govintl.jsonl` — 11,587 contrastive triplets, each with:

- **anchor** — a query (`search_query: ...`)
- **positive** — the correct section text (`search_document: ...`)
- **negative** — a *confusingly similar* section from the same chapter (hard negative)

The negatives are hand-curated hard negatives (e.g. Theft vs Robbery vs Extortion),
which makes `TripletLoss` the right training objective.

## Training

```bash
python train.py
```

- Base model: `nomic-ai/nomic-embed-text-v1.5` (downloaded to `nomic-embed-text-v1.5-base/`)
- Loss: `TripletLoss` (cosine distance, margin 0.5)
- 5 epochs, batch 16, max_seq_len 512, fp32
- Trainer: modern `SentenceTransformerTrainer` API

### Result

| Model | Triplet accuracy (held-out) |
|-------|-----------------------------|
| Base `nomic-embed-text-v1.5` | 0.9552 |
| Fine-tuned | **0.9983** |

## Recovering the saved model

`nomic-bert` + this `sentence-transformers` version save the 12 transformer layers
under a doubled `encoder.encoder.*` key prefix, so checkpoints fail to reload cleanly.
`recover.py` strips the extra prefix and writes a clean, loadable model to
`fine_tuned_model_fixed/`.

```bash
python recover.py   # writes & verifies fine_tuned_model_fixed/
python verify.py    # scores every saved artifact on the eval split
```

## Using the model

```python
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("fine_tuned_model_fixed", trust_remote_code=True)
emb = m.encode(["search_query: What constitutes murder under the new criminal code?"])
```

> Note: model weights are not committed (too large for git). Re-run `train.py` +
> `recover.py` to regenerate, or publish weights to the HuggingFace Hub.

## Files

| File | Purpose |
|------|---------|
| `train.py` | Fine-tuning script |
| `verify.py` | Score each saved artifact on the eval split |
| `recover.py` | Fix the `encoder.encoder.*` prefix bug and re-save |
| `prompt.txt` | Prompt used to synthesize the dataset |
| `1/` | Per-chapter generated JSON + source `bns.md` |
| `2/` | Final training JSONL |
