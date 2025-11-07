
import os
import math
import argparse
import time
import csv
import json
from datetime import datetime
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data.dataset import ParallelTextDataset
from .model.transformer import TransformerMT
from .utils import LabelSmoothingLoss, NoamScheduler, set_seed, collate_sentences, lengths_to_pad_mask

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', type=str, required=True)
    ap.add_argument('--spm_src', type=str, required=True)
    ap.add_argument('--spm_tgt', type=str, required=True)
    ap.add_argument('--save_dir', type=str, default='checkpoints')
    ap.add_argument('--log_dir', type=str, default='logs')
    ap.add_argument('--tensorboard', action='store_true', help='Enable TensorBoard logging (if installed)')

    ap.add_argument('--d_model', type=int, default=512)
    ap.add_argument('--n_heads', type=int, default=8)
    ap.add_argument('--num_layers', type=int, default=6)
    ap.add_argument('--d_ff', type=int, default=2048)
    ap.add_argument('--dropout', type=float, default=0.1)

    ap.add_argument('--init_ckpt', type=str, default='', help='Warm-start: load model weights only')
    ap.add_argument('--resume_ckpt', type=str, default='', help='Resume full training state (model+opt+sched+step)')
    ap.add_argument('--strict_load', action='store_true', help='Strict state_dict load (default: False)')


    ap.add_argument('--max_len', type=int, default=256)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--tokens_per_batch', action='store_true', help='Use token-based dynamic batching (simple)')
    ap.add_argument('--lr_factor', type=float, default=1.0)
    ap.add_argument('--warmup_steps', type=int, default=4000)
    ap.add_argument('--label_smoothing', type=float, default=0.1)

    ap.add_argument('--max_epochs', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--val_bleu_every', type=int, default=0, help='Compute quick greedy BLEU on valid each N epochs (0=off)')
    ap.add_argument('--val_decode_every', type=int, default=1, help='Decode+score every N epochs (0=off)')
    ap.add_argument('--val_decode_samples', type=int, default=100, help='How many valid samples to decode')
    ap.add_argument('--val_decode_max_len', type=int, default=128, help='Max decode length')
    ap.add_argument('--decode_device', type=str, default='auto', choices=['auto','cpu','cuda'],
                    help='Device for decode monitor (auto=use training device)')

    return ap.parse_args()

def maybe_tb_writer(enabled: bool, log_dir: str):
    if not enabled:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(log_dir=log_dir)
    except Exception as e:
        print(f'[warn] TensorBoard unavailable: {e}')
        return None

def ensure_csv(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['timestamp','step','epoch','split','loss','tokens','lr','grad_norm','tok_per_sec'])

def append_csv(path: str, row):
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(row)

def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)

def param_grad_norm(model: nn.Module) -> float:
    norms = []
    for p in model.parameters():
        if p.grad is not None:
            norms.append(p.grad.detach().norm(2))
    if not norms:
        return 0.0
    return torch.norm(torch.stack(norms), 2).item()

@torch.no_grad()
def quick_valid_bleu(model, valid_loader, sp_src, sp_tgt, device='cpu', max_len=128, limit=256):
    # Very lightweight: greedy decode a small subset and compute chrF/quick BLEU via sacrebleu
    import sacrebleu
    from .decode import greedy_decode
    from .utils import lengths_to_pad_mask
    hyps, refs = [], []
    model.eval()
    count = 0
    for batch in valid_loader:
        src_ids = batch.src_ids.to(device)
        src_pad = lengths_to_pad_mask(batch.src_lens.to(device), src_ids.size(1))
        bos_id = sp_tgt.bos_id() if sp_tgt.bos_id() >= 0 else 1
        eos_id = sp_tgt.eos_id() if sp_tgt.eos_id() >= 0 else 2

        ys = greedy_decode(model, src_ids, src_pad, bos_id, eos_id, max_len=max_len, device=device)
        for row, tgt in zip(ys.tolist(), batch.tgt_out.tolist()):
            # detokenize hyp
            if row and row[0] == bos_id:
                row = row[1:]
            if eos_id in row:
                row = row[:row.index(eos_id)]
            hyps.append(sp_tgt.decode(row))
            # detokenize ref (from ids)
            ref_ids = [tid for tid in tgt if tid != sp_tgt.pad_id()]
            if sp_tgt.eos_id() in ref_ids:
                ref_ids = ref_ids[:ref_ids.index(sp_tgt.eos_id())]
            refs.append(sp_tgt.decode(ref_ids))
            count += 1
            if count >= limit:
                break
        if count >= limit:
            break
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    chrf = sacrebleu.corpus_chrf(hyps, [refs])
    return {'bleu': bleu.score, 'chrf': chrf.score, 'n_samples': len(hyps)}

@torch.no_grad()
def decode_monitor(model, valid_loader, sp_src, sp_tgt, log_dir, epoch,
                   device='auto', max_len=128, limit=100, writer=None):
    """Greedy-decode a small valid subset and log BLEU/chrF + a few samples."""
    import os, json
    from itertools import islice
    import sacrebleu
    from .decode import greedy_decode
    from .utils import lengths_to_pad_mask

    # pick device
    model_device = next(model.parameters()).device
    if device == 'auto':
        d = model_device
    elif device == 'cpu':
        d = torch.device('cpu')
        if model_device.type != 'cpu':
            model.to(d)
            torch.cuda.empty_cache()
    else:  # 'cuda'
        d = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if model_device != d:
            model.to(d)

    model.eval()
    os.makedirs(log_dir, exist_ok=True)

    hyps, refs, samples = [], [], []
    taken = 0
    for batch in valid_loader:
        if taken >= limit:
            break
        # Move minimal tensors
        src_ids = batch.src_ids.to(d)
        src_pad = lengths_to_pad_mask(batch.src_lens.to(d), src_ids.size(1))
        bos_id = sp_tgt.bos_id() if sp_tgt.bos_id() >= 0 else 1
        eos_id = sp_tgt.eos_id() if sp_tgt.eos_id() >= 0 else 2

        ys = greedy_decode(model, src_ids, src_pad, bos_id, eos_id, max_len=max_len, device=str(d))
        # Detok hyps + refs (truncate to limit)
        for hyp_ids, tgt_ids in zip(ys.tolist(), batch.tgt_out.tolist()):
            # hyp: strip BOS, cut at EOS
            if hyp_ids and hyp_ids[0] == bos_id:
                hyp_ids = hyp_ids[1:]
            if eos_id in hyp_ids:
                hyp_ids = hyp_ids[:hyp_ids.index(eos_id)]
            hyp = sp_tgt.decode(hyp_ids)

            # ref: cut at EOS, drop PADs
            ref_ids = [tid for tid in tgt_ids if tid != sp_tgt.pad_id()]
            if sp_tgt.eos_id() in ref_ids:
                ref_ids = ref_ids[:ref_ids.index(sp_tgt.eos_id())]
            ref = sp_tgt.decode(ref_ids)

            hyps.append(hyp)
            refs.append(ref)
            if len(samples) < 3:
                # also keep source text for first 3 examples
                src_ids_row = src_ids[len(samples)].tolist()
                if sp_src.eos_id() in src_ids_row:
                    src_ids_row = src_ids_row[:src_ids_row.index(sp_src.eos_id())]
                src_txt = sp_src.decode([x for x in src_ids_row if x != sp_src.pad_id()])
                samples.append({"src": src_txt, "ref": ref, "hyp": hyp})
            taken += 1
            if taken >= limit:
                break

    # Guard against empties
    pairs = [(h.strip(), r.strip()) for h, r in zip(hyps, refs) if h.strip() and r.strip()]
    if not pairs:
        metrics = {"bleu": 0.0, "chrf": 0.0, "n_samples": 0}
    else:
        hyps2, refs2 = zip(*pairs)
        bleu = sacrebleu.corpus_bleu(hyps2, [refs2], smooth_method="exp", use_effective_order=True, tokenize="intl")
        chrf = sacrebleu.corpus_chrf(hyps2, [refs2])
        metrics = {"bleu": bleu.score, "chrf": chrf.score, "n_samples": len(hyps2)}

    # Save logs
    with open(os.path.join(log_dir, f'val_decode_epoch_{epoch}.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    with open(os.path.join(log_dir, f'val_decode_samples_epoch_{epoch}.jsonl'), 'w', encoding='utf-8') as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')

    # TB
    if writer:
        writer.add_scalar('valid/bleu', metrics['bleu'], epoch)
        writer.add_scalar('valid/chrf', metrics['chrf'], epoch)

    # Console preview
    print(f"[decode] epoch {epoch}  n={metrics['n_samples']}  BLEU={metrics['bleu']:.2f}  chrF={metrics['chrf']:.2f}")
    for i, s in enumerate(samples):
        print(f"[sample {i}] src: {s['src'][:120]}")
        print(f"[sample {i}] ref: {s['ref'][:120]}")
        print(f"[sample {i}] hyp: {s['hyp'][:120]}")



def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # Persist run config
    save_json(vars(args), os.path.join(args.log_dir, 'hparams.json'))

    train_src = os.path.join(args.data_dir, 'train.src.txt')
    train_tgt = os.path.join(args.data_dir, 'train.tgt.txt')
    valid_src = os.path.join(args.data_dir, 'valid.src.txt')
    valid_tgt = os.path.join(args.data_dir, 'valid.tgt.txt')

    train_ds = ParallelTextDataset(train_src, train_tgt, args.spm_src, args.spm_tgt, max_len=args.max_len)
    valid_ds = ParallelTextDataset(valid_src, valid_tgt, args.spm_src, args.spm_tgt, max_len=args.max_len)

    pad_id_src = train_ds.pad_id_src
    pad_id_tgt = train_ds.pad_id_tgt

    collate_fn = lambda batch: collate_sentences(batch, pad_id_src, pad_id_tgt, tokens_per_batch=args.tokens_per_batch, max_tokens=args.batch_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size if not args.tokens_per_batch else 64, shuffle=True, collate_fn=collate_fn)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    import sentencepiece as spm
    sp_src = spm.SentencePieceProcessor(model_file=args.spm_src)
    sp_tgt = spm.SentencePieceProcessor(model_file=args.spm_tgt)
    src_vocab, tgt_vocab = sp_src.get_piece_size(), sp_tgt.get_piece_size()

    model = TransformerMT(
        src_vocab_size=src_vocab,
        tgt_vocab_size=tgt_vocab,
        d_model=args.d_model,
        n_heads=args.n_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        pad_id_src=pad_id_src,
        pad_id_tgt=pad_id_tgt,
        tie_embeddings=True,
    ).to(args.device)

    criterion = nn.CrossEntropyLoss(
        ignore_index=pad_id_tgt,
        label_smoothing=args.label_smoothing
    )
    optimizer = torch.optim.Adam(model.parameters(), betas=(0.9, 0.98), eps=1e-9)
    scheduler = NoamScheduler(optimizer, d_model=args.d_model, warmup_steps=args.warmup_steps, factor=args.lr_factor)
    
    # ---- Load checkpoints for warm-start or resume ----
    if args.resume_ckpt:
        ckpt = torch.load(args.resume_ckpt, map_location=args.device)
        model.load_state_dict(ckpt['model'], strict=args.strict_load)
        optimizer.load_state_dict(ckpt['optimizer'])
        # handle our Noam scheduler step
        if 'sched_step' in ckpt:
            scheduler._step = ckpt['sched_step']  # NoamScheduler keeps an internal step
        print(f"[resume] Loaded full state from {args.resume_ckpt}")

    elif args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location=args.device)
        model.load_state_dict(ckpt['model'], strict=False)   # usually strict=False to allow head-size drift
        # fresh optimizer/scheduler on purpose
        print(f"[init] Loaded model weights from {args.init_ckpt}")

    # Logging setup
    csv_path = os.path.join(args.log_dir, 'training_log.csv')
    ensure_csv(csv_path)
    history = []
    writer = maybe_tb_writer(args.tensorboard, args.log_dir)
    global_step = 0

    best_val = float('inf')
    best_path = os.path.join(args.save_dir, 'best.pt')

    for epoch in range(11, args.max_epochs + 1):
        model.train()
        total_loss, n_tokens = 0.0, 0
        start_time = time.time()
        pbar = tqdm(train_loader, desc=f'Epoch {epoch} [train]')

        for batch in pbar:
            t0 = time.time()
            src_ids = batch.src_ids.to(args.device)       # (B, S)
            tgt_inp = batch.tgt_inp.to(args.device)       # (B, T)
            tgt_out = batch.tgt_out.to(args.device)       # (B, T)
            src_pad = lengths_to_pad_mask(batch.src_lens.to(args.device), src_ids.size(1))  # (B, S) True for pad
            tgt_pad = lengths_to_pad_mask(batch.tgt_lens.to(args.device), tgt_inp.size(1))  # (B, T)

            logits = model(src_ids, tgt_inp, src_pad, tgt_pad)   # (B, T, V)
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),             # (B*T, V)
                tgt_out.reshape(-1)                              # (B*T,)
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = param_grad_norm(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scheduler.step()  # also updates lr + optimizer.step()

            # Logging for this step
            tokens = (tgt_out != pad_id_tgt).sum().item()
            n_tokens += tokens
            total_loss += loss.item() * tokens
            lr = optimizer.param_groups[0]['lr']
            dt = max(1e-9, time.time() - t0)
            tps = tokens / dt

            global_step += 1
            pbar.set_postfix(loss=total_loss / max(1, n_tokens), lr=lr)

            timestamp = datetime.utcnow().isoformat()
            append_csv(csv_path, [timestamp, global_step, epoch, 'train', f'{loss.item():.6f}', tokens, f'{lr:.8f}', f'{grad_norm:.6f}', f'{tps:.2f}'])

            if writer:
                writer.add_scalar('train/loss', loss.item(), global_step)
                writer.add_scalar('train/lr', lr, global_step)
                writer.add_scalar('train/grad_norm', grad_norm, global_step)
                writer.add_scalar('train/tokens_per_sec', tps, global_step)

        # Validation
        model.eval()
        val_loss, val_tokens = 0.0, 0
        with torch.no_grad():
            for batch in tqdm(valid_loader, desc=f'Epoch {epoch} [valid]'):
                src_ids = batch.src_ids.to(args.device)
                tgt_inp = batch.tgt_inp.to(args.device)
                tgt_out = batch.tgt_out.to(args.device)
                src_pad = lengths_to_pad_mask(batch.src_lens.to(args.device), src_ids.size(1))
                tgt_pad = lengths_to_pad_mask(batch.tgt_lens.to(args.device), tgt_inp.size(1))

                logits = model(src_ids, tgt_inp, src_pad, tgt_pad)   # (B, T, V)
                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),             # (B*T, V)
                    tgt_out.reshape(-1)                              # (B*T,)
                )
                tokens = (tgt_out != pad_id_tgt).sum().item()
                val_loss += loss.item() * tokens
                val_tokens += tokens

        val_metric = val_loss / max(1, val_tokens)
        hist_item = {'epoch': epoch, 'train_loss': total_loss/max(1,n_tokens), 'valid_loss': val_metric}
        history.append(hist_item)
        save_json({'best_valid_loss': min(h['valid_loss'] for h in history), 'history': history}, os.path.join(args.log_dir, 'metrics.json'))
        append_csv(csv_path, [datetime.utcnow().isoformat(), global_step, epoch, 'valid', f'{val_metric:.6f}', val_tokens, optimizer.param_groups[0]['lr'], '', ''])

        if writer:
            writer.add_scalar('valid/loss', val_metric, global_step)
        
        
        # Optional decode+score monitor
        if args.val_decode_every > 0 and (epoch % args.val_decode_every == 0):
            decode_monitor(
                model=model,
                valid_loader=valid_loader,
                sp_src=sp_src,
                sp_tgt=sp_tgt,
                log_dir=args.log_dir,
                epoch=epoch,
                device=args.decode_device,
                max_len=args.val_decode_max_len,
                limit=args.val_decode_samples,
                writer=writer
            )

        # Optional quick BLEU
        if args.val_bleu_every > 0 and (epoch % args.val_bleu_every == 0):
            try:
                scores = quick_valid_bleu(model, valid_loader, sp_src, sp_tgt, device=args.device, max_len=min(128, args.max_len), limit=256)
                save_json(scores, os.path.join(args.log_dir, f'bleu_epoch_{epoch}.json'))
                if writer:
                    writer.add_scalar('valid/bleu', scores['bleu'], global_step)
                    writer.add_scalar('valid/chrf', scores['chrf'], global_step)
            except Exception as e:
                print(f'[warn] quick BLEU failed: {e}')

        print(f'Epoch {epoch}: train_loss={total_loss/max(1,n_tokens):.4f}  valid_loss={val_metric:.4f}')

        # Save best
        if val_metric < best_val:
            best_val = val_metric
            to_save = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'args': vars(args),
            'src_vocab': src_vocab,
            'tgt_vocab': tgt_vocab,
            'best_valid_loss': best_val,
            'sched_step': getattr(scheduler, '_step', 0),
            }
            torch.save(to_save, best_path)   # and similarly for "last.pt"

            print(f'>> Saved best to {best_path}')
            
        last_path = os.path.join(args.save_dir, f'model_{epoch}.pt')
        to_save_last = {
        'model': model.state_dict(),
        'args': vars(args),
        'src_vocab': src_vocab,
        'tgt_vocab': tgt_vocab,
        }
        torch.save(to_save_last, last_path)

    last_path = os.path.join(args.save_dir, 'last.pt')
    to_save_last = {
    'model': model.state_dict(),
    'args': vars(args),
    'src_vocab': src_vocab,
    'tgt_vocab': tgt_vocab,
    }
    torch.save(to_save_last, last_path)   # and similarly for "last.pt"

    #torch.save({'model': model.state_dict(), 'args': vars(args), 'src_vocab': src_vocab, 'tgt_vocab': tgt_vocab}, last_path)
    print(f'>> Saved last to {last_path}')
    if writer:
        writer.close()

if __name__ == '__main__':
    main()
