from typing import Optional, List, Tuple
import math
import torch
import torch.nn as nn
from dataclasses import dataclass

class LabelSmoothingLoss(nn.Module):
    def __init__(self, vocab_size: int, pad_id: int, smoothing: float = 0.1):
        super().__init__()
        # sum reduction; we'll divide by #non-pad tokens
        self.criterion = nn.KLDivLoss(reduction='sum')
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: (B, T, V), target: (B, T)
        B, T, V = logits.size()
        log_probs = torch.log_softmax(logits, dim=-1)  # (B,T,V)

        with torch.no_grad():
            # Distribute smoothing mass across all tokens except the true label
            true_dist = torch.full_like(log_probs, self.smoothing / (V - 1))
            true_dist.scatter_(2, target.unsqueeze(2), 1.0 - self.smoothing)
            # Never put mass on PAD token
            if 0 <= self.pad_id < V:
                true_dist[:, :, self.pad_id] = 0.0

        # Mask out PAD positions using a 2D mask (B,T) so indexing returns (N,V)
        non_pad = (target != self.pad_id)  # (B,T)
        n = non_pad.sum()
        if n == 0:
            return torch.tensor(0.0, device=logits.device)

        loss = self.criterion(log_probs[non_pad], true_dist[non_pad])  # (N,V)
        return loss / n


class NoamScheduler:
    """ Classic Transformer LR schedule: d_model^{-0.5} * min(step^{-0.5}, step * warmup^{-1.5}) """
    def __init__(self, optimizer: torch.optim.Optimizer, d_model: int, warmup_steps: int = 4000, factor: float = 1.0):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.factor = factor
        self._step = 0

    def step(self):
        self._step += 1
        lr = self.factor * (self.d_model ** (-0.5) * min(self._step ** (-0.5), self._step * (self.warmup_steps ** -1.5)))
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr
        self.optimizer.step()

    def zero_grad(self):
        self.optimizer.zero_grad()

def set_seed(seed: int = 42):
    import random, numpy as np, torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

@dataclass
class Batch:
    src_ids: torch.Tensor
    src_lens: torch.Tensor
    tgt_inp: torch.Tensor
    tgt_out: torch.Tensor
    tgt_lens: torch.Tensor

def collate_sentences(batch, pad_id_src: int, pad_id_tgt: int, tokens_per_batch: bool = False, max_tokens: int = 4096):
    """Dynamic padding. If tokens_per_batch=True, groups examples until tokens ~ max_tokens."""
    import torch
    # batch: list of tuples (src_ids, tgt_ids)
    src_seqs, tgt_seqs = zip(*batch)  # lists of List[int]
    if not tokens_per_batch:
        # pad to max length in this batch
        src_lens = torch.tensor([len(s) for s in src_seqs], dtype=torch.long)
        tgt_lens = torch.tensor([len(t) for t in tgt_seqs], dtype=torch.long)
        max_src = int(src_lens.max())
        max_tgt = int(tgt_lens.max())

        src_ids = torch.full((len(src_seqs), max_src), pad_id_src, dtype=torch.long)
        tgt_inp = torch.full((len(tgt_seqs), max_tgt), pad_id_tgt, dtype=torch.long)
        tgt_out = torch.full((len(tgt_seqs), max_tgt), pad_id_tgt, dtype=torch.long)

        for i, (s, t) in enumerate(zip(src_seqs, tgt_seqs)):
            src_ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            # decoder inputs: <bos> y_0 ... y_{T-1}
            tgt_inp[i, :len(t)-1] = torch.tensor(t[:-1], dtype=torch.long)
            # decoder outputs/labels: y_1 ... y_T <eos>
            tgt_out[i, :len(t)-1] = torch.tensor(t[1:], dtype=torch.long)

        return Batch(src_ids=src_ids, src_lens=src_lens, tgt_inp=tgt_inp, tgt_out=tgt_out, tgt_lens=tgt_lens)

    # If tokens_per_batch, we won't actually regroup here (that's a sampler's job). Keep simple:
    return collate_sentences(batch, pad_id_src, pad_id_tgt, tokens_per_batch=False)

def lengths_to_pad_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    import torch
    B = lengths.size(0)
    L = int(max_len) if max_len is not None else int(lengths.max())
    rng = torch.arange(L, device=lengths.device).unsqueeze(0).expand(B, L)
    return rng >= lengths.unsqueeze(1)  # True for pads