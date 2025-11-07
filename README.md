# Transformer Machine Translation — From Scratch (PyTorch)

A clean, minimal, **from-scratch** implementation of the original Transformer architecture
for neural machine translation (seq2seq) with:
- Scaled dot‑product attention and multi‑head attention
- Sinusoidal positional encodings
- Position‑wise feed‑forward networks
- Encoder/Decoder stack with residuals + LayerNorm (pre‑norm)
- Label smoothing loss
- Noam (warmup) learning rate scheduler
- Greedy and Beam search decoding
- SentencePiece tokenization utilities


> This repo is self‑contained and built for learning + strong baselines.
> It avoids framework magic and keeps the math explicit.

## Quickstart

1) **Install** (Python 3.10+ is recommended):

```bash
pip install -r requirements.txt
```

2) **Prepare tokenizers** (SentencePiece):
Put your raw text (one sentence per line, aligned) into:
```
data/train.src.txt
data/train.tgt.txt
data/valid.src.txt
data/valid.tgt.txt
```

Train SentencePiece models (adjust vocab sizes):
```bash
bash scripts/prepare_sentencepiece.sh data 16000 16000
```
This will create `spm_src.model`, `spm_tgt.model` in the data folder.

3) **Train**:
```bash
python -m src.train   --data_dir data   --spm_src data/spm_src.model   --spm_tgt data/spm_tgt.model   --save_dir checkpoints   --d_model 512 --n_heads 8 --num_layers 6 --d_ff 2048   --dropout 0.1 --batch_size 4096 --tokens_per_batch   --max_epochs 10 --warmup_steps 4000
```

- Use `--tokens_per_batch` to enable *dynamic batching* based on tokens instead of fixed sentences.
- If you prefer a fixed number of sentences per batch, omit `--tokens_per_batch` and set `--batch_size` to an integer like 64.

4) **Decode** a file (greedy):
```bash
python -m src.decode   --ckpt checkpoints/best.pt   --spm_src data/spm_src.model   --spm_tgt data/spm_tgt.model   --input data/valid.src.txt   --output outputs/valid.pred.txt
```

5) **Evaluate** (BLEU via sacrebleu):
```bash
python -m src.evaluate   --references data/valid.tgt.txt   --hypotheses outputs/valid.pred.txt
```

## Repo Layout

```
.
├── requirements.txt
├── scripts/
│   └── prepare_sentencepiece.sh
├── src/
│   ├── data/
│   │   ├── dataset.py
│   │   └── tokenize.py
│   ├── model/
│   │   ├── layers.py
│   │   ├── mask.py
│   │   └── transformer.py
│   ├── utils.py
│   ├── train.py
│   ├── decode.py
│   └── evaluate.py
└── README.md
```

## Notes

- The implementation uses **pre‑norm** LayerNorm for stability.
- Attention masks are handled explicitly: padding masks and causal masks are combined as additive masks.
- Label smoothing helps regularize and improves calibration.
- The Noam schedule is the classic Transformer warmup schedule.

Happy training! ✨

## Logging & Analysis

- All runs log to `--log_dir` (default: `logs/`)
  - `training_log.csv` — per-step rows with: timestamp, step, epoch, split (train/valid), loss, tokens, lr, grad_norm, tokens/sec
  - `metrics.json` — per-epoch history and best valid loss
  - `hparams.json` — the exact CLI args used

- Enable TensorBoard with `--tensorboard` and then run:
  ```bash
  tensorboard --logdir logs
  ```

- Optional lightweight dev BLEU/chrF on validation: add `--val_bleu_every 1` (or N) to compute every N epochs (greedy decode on a small subset).
