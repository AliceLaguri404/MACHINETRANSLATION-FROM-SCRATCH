import os
import argparse
import torch
from tqdm import tqdm
import sentencepiece as spm

from .model.transformer import TransformerMT
from .utils import lengths_to_pad_mask

@torch.no_grad()
def greedy_decode(model, src_ids, src_pad_mask, bos_id, eos_id, max_len=256, device='cpu'):
    B = src_ids.size(0)
    memory = model.encode(src_ids.to(device), src_pad_mask.to(device))  # (B, S, d)
    # Start with BOS
    ys = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    for _ in range(max_len - 1):
        tgt_pad_mask = torch.zeros((B, ys.size(1)), dtype=torch.bool, device=device)
        dec_out = model.decode(ys, memory, src_pad_mask.to(device), tgt_pad_mask)  # (B, T, d)
        logits = model.generator(dec_out[:, -1:, :])  # (B, 1, V)
        next_tok = torch.argmax(logits.squeeze(1), dim=-1)  # (B,)
        ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
        finished |= next_tok.eq(eos_id)
        if finished.all():
            break
    return ys

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, required=True)
    ap.add_argument('--spm_src', type=str, required=True)
    ap.add_argument('--spm_tgt', type=str, required=True)
    ap.add_argument('--input', type=str, required=True)
    ap.add_argument('--output', type=str, required=True)
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--max_len', type=int, default=256)
    return ap.parse_args()

def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    sp_src = spm.SentencePieceProcessor(model_file=args.spm_src)
    sp_tgt = spm.SentencePieceProcessor(model_file=args.spm_tgt)

    pad_id_src = sp_src.pad_id() if sp_src.pad_id() >= 0 else 0
    pad_id_tgt = sp_tgt.pad_id() if sp_tgt.pad_id() >= 0 else 0
    bos_id = sp_tgt.bos_id() if sp_tgt.bos_id() >= 0 else 1
    eos_id = sp_tgt.eos_id() if sp_tgt.eos_id() >= 0 else 2

    ckpt = torch.load(args.ckpt, map_location=args.device)
    cfg = ckpt['args']
    model = TransformerMT(
        src_vocab_size=ckpt['src_vocab'],
        tgt_vocab_size=ckpt['tgt_vocab'],
        d_model=cfg['d_model'],
        n_heads=cfg['n_heads'],
        num_layers=cfg['num_layers'],
        d_ff=cfg['d_ff'],
        dropout=cfg['dropout'],
        pad_id_src=pad_id_src,
        pad_id_tgt=pad_id_tgt,
        tie_embeddings=True,
    ).to(args.device)
    model.load_state_dict(ckpt['model'], strict=True)
    model.eval()

    # Read inputs
    with open(args.input, encoding='utf-8') as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    outputs = []
    for i in tqdm(range(0, len(lines), 16), desc='Decoding'):
        batch = lines[i:i+16]
        src_ids = [sp_src.encode(s, out_type=int)[:args.max_len] for s in batch]
        src_ids = [s + [sp_src.eos_id() if sp_src.eos_id() >= 0 else 2] for s in src_ids]
        lens = torch.tensor([len(s) for s in src_ids], dtype=torch.long)
        max_s = int(lens.max())
        pad = pad_id_src

        S = torch.full((len(src_ids), max_s), pad, dtype=torch.long)
        for bi, ids in enumerate(src_ids):
            S[bi, :len(ids)] = torch.tensor(ids, dtype=torch.long)

        src_pad = lengths_to_pad_mask(lens, max_len=max_s)
        ys = greedy_decode(model, S, src_pad, bos_id, eos_id, max_len=args.max_len, device=args.device)
        
        # Convert ids to text (skip bos, stop at eos)
        for row in ys.tolist():
            if row and row[0] == bos_id:
                row = row[1:]
            if eos_id in row:
                row = row[:row.index(eos_id)]
            
            outputs.append(sp_tgt.decode(row))

    with open(args.output, 'w', encoding='utf-8') as f:
        for s in outputs:
            f.write(s + "\n")

    print(f'Wrote {len(outputs)} translations to {args.output}')

if __name__ == '__main__':
    main()