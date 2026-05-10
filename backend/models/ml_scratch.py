"""
Seq2Seq with Attention — Built from Scratch
=============================================
Educational implementation of the neural machine translation architecture
described in "Attention Is All You Need" (Vaswani et al., 2017) and
"Neural Machine Translation by Jointly Learning to Align and Translate"
(Bahdanau et al., 2015).

This module is NOT used in production (we use Helsinki-NLP for that),
but shows the underlying ML algorithms.

Usage:
  python ml_scratch.py --train   # train on a small corpus
  python ml_scratch.py --demo    # run inference demo
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random
import numpy as np
from typing import Optional

# ── 1. POSITIONAL ENCODING ────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    """
    Injects position information using sine/cosine functions.
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# ── 2. MULTI-HEAD SELF-ATTENTION ──────────────────────────────────────────────
class MultiHeadAttention(nn.Module):
    """
    Multi-head scaled dot-product attention.
    Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) * V
    """
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ):
        B = q.size(0)

        # Linear projections + split into heads
        Q = self.W_q(q).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(k).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(v).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = self.dropout(F.softmax(scores, dim=-1))

        # Context
        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(B, -1, self.num_heads * self.d_k)
        return self.W_o(context), attn


# ── 3. FEED-FORWARD NETWORK ───────────────────────────────────────────────────
class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


# ── 4. ENCODER LAYER ─────────────────────────────────────────────────────────
class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn  = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff         = FeedForward(d_model, d_ff, dropout)
        self.norm1      = nn.LayerNorm(d_model)
        self.norm2      = nn.LayerNorm(d_model)
        self.dropout    = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        # Self-attention + residual
        attn_out, _ = self.self_attn(x, x, x, src_mask)
        x = self.norm1(x + self.dropout(attn_out))
        # Feed-forward + residual
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x


# ── 5. DECODER LAYER ─────────────────────────────────────────────────────────
class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn  = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff         = FeedForward(d_model, d_ff, dropout)
        self.norm1      = nn.LayerNorm(d_model)
        self.norm2      = nn.LayerNorm(d_model)
        self.norm3      = nn.LayerNorm(d_model)
        self.dropout    = nn.Dropout(dropout)

    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        # Masked self-attention (causal)
        attn_out, _   = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_out))
        # Cross-attention over encoder output
        attn_out, attn_weights = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(attn_out))
        # Feed-forward
        x = self.norm3(x + self.dropout(self.ff(x)))
        return x, attn_weights


# ── 6. FULL TRANSFORMER MODEL ────────────────────────────────────────────────
class Seq2SeqTransformer(nn.Module):
    """
    Full Encoder-Decoder Transformer for sequence-to-sequence translation.
    
    Hyperparameters (default = small, trainable on CPU):
      d_model   = 256   (embedding dimension)
      num_heads = 4     (attention heads)
      num_layers= 3     (encoder + decoder layers each)
      d_ff      = 512   (feed-forward inner dimension)
      dropout   = 0.1
    """
    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        d_model: int    = 256,
        num_heads: int  = 4,
        num_layers: int = 3,
        d_ff: int       = 512,
        max_len: int    = 256,
        dropout: float  = 0.1,
        pad_idx: int    = 0,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model

        self.src_embed = nn.Embedding(src_vocab, d_model, padding_idx=pad_idx)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model, padding_idx=pad_idx)
        self.pos_enc   = PositionalEncoding(d_model, max_len, dropout)

        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.decoder_layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.output_proj = nn.Linear(d_model, tgt_vocab)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_src_mask(self, src):
        """Padding mask for source."""
        return (src != self.pad_idx).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt):
        """Causal (autoregressive) mask for target."""
        B, T = tgt.shape
        pad_mask  = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)
        causal    = torch.tril(torch.ones(T, T, device=tgt.device)).bool()
        return pad_mask & causal.unsqueeze(0).unsqueeze(0)

    def encode(self, src):
        src_mask = self.make_src_mask(src)
        x = self.pos_enc(self.src_embed(src) * math.sqrt(self.d_model))
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return x, src_mask

    def decode(self, tgt, enc_output, src_mask):
        tgt_mask = self.make_tgt_mask(tgt)
        x = self.pos_enc(self.tgt_embed(tgt) * math.sqrt(self.d_model))
        attn_weights = None
        for layer in self.decoder_layers:
            x, attn_weights = layer(x, enc_output, src_mask, tgt_mask)
        return self.output_proj(x), attn_weights

    def forward(self, src, tgt):
        enc_output, src_mask = self.encode(src)
        logits, attn         = self.decode(tgt, enc_output, src_mask)
        return logits, attn

    @torch.no_grad()
    def greedy_decode(self, src, sos_idx: int, eos_idx: int, max_len: int = 100):
        """Greedy autoregressive decoding."""
        self.eval()
        enc_output, src_mask = self.encode(src)
        tgt = torch.tensor([[sos_idx]], device=src.device)

        for _ in range(max_len):
            logits, _ = self.decode(tgt, enc_output, src_mask)
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tgt = torch.cat([tgt, next_tok], dim=1)
            if next_tok.item() == eos_idx:
                break
        return tgt.squeeze(0).tolist()

    @torch.no_grad()
    def beam_search(self, src, sos_idx: int, eos_idx: int, beam_size: int = 4, max_len: int = 100):
        """
        Beam search decoding.
        Maintains beam_size hypotheses at each step,
        selecting the top-k most probable continuations.
        """
        self.eval()
        enc_output, src_mask = self.encode(src)
        device = src.device

        # (score, sequence)
        beams = [(0.0, [sos_idx])]
        completed = []

        for _ in range(max_len):
            candidates = []
            for score, seq in beams:
                if seq[-1] == eos_idx:
                    completed.append((score, seq))
                    continue
                tgt = torch.tensor([seq], device=device)
                logits, _ = self.decode(tgt, enc_output, src_mask)
                log_probs = F.log_softmax(logits[:, -1, :], dim=-1).squeeze(0)
                top_probs, top_ids = log_probs.topk(beam_size)
                for prob, tok in zip(top_probs.tolist(), top_ids.tolist()):
                    candidates.append((score + prob, seq + [tok]))

            if not candidates:
                break
            candidates.sort(key=lambda x: x[0] / len(x[1]), reverse=True)
            beams = candidates[:beam_size]

        completed += beams
        completed.sort(key=lambda x: x[0] / len(x[1]), reverse=True)
        return completed[0][1] if completed else [sos_idx, eos_idx]


# ── 7. TRAINING UTILITIES ─────────────────────────────────────────────────────
class LabelSmoothingLoss(nn.Module):
    """
    Label smoothing loss: distributes confidence ε to all classes.
    Improves generalization vs. hard cross-entropy targets.
    """
    def __init__(self, vocab_size: int, pad_idx: int, smoothing: float = 0.1):
        super().__init__()
        self.criterion  = nn.KLDivLoss(reduction="sum")
        self.pad_idx    = pad_idx
        self.smoothing  = smoothing
        self.confidence = 1.0 - smoothing
        self.vocab_size = vocab_size

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        B, T, V = logits.shape
        logits  = logits.view(-1, V)
        targets = targets.view(-1)

        # Build smooth distribution
        smooth_dist = torch.full((logits.size(0), V), self.smoothing / (V - 2), device=logits.device)
        smooth_dist[:, self.pad_idx] = 0
        smooth_dist.scatter_(1, targets.unsqueeze(1), self.confidence)

        # Zero out pad positions
        mask = (targets != self.pad_idx)
        smooth_dist[~mask] = 0

        loss = self.criterion(F.log_softmax(logits, dim=-1), smooth_dist)
        return loss / mask.sum()


def get_lr_scheduler(optimizer, d_model: int, warmup_steps: int = 4000):
    """
    Transformer learning rate schedule:
    lr = d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5))
    """
    def lr_lambda(step):
        step = max(step, 1)
        return d_model**(-0.5) * min(step**(-0.5), step * warmup_steps**(-1.5))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ── 8. DEMO TRAINING LOOP ────────────────────────────────────────────────────
def demo_train():
    """
    Toy training demo on English ↔ Spanish number words.
    Shows the full training pipeline.
    """
    # Tiny vocab for demo
    NUMBERS_EN = ["zero","one","two","three","four","five","six","seven","eight","nine"]
    NUMBERS_ES = ["cero","uno","dos","tres","cuatro","cinco","seis","siete","ocho","nueve"]

    SRC_VOCAB = {"<pad>":0,"<sos>":1,"<eos>":2} | {w:i+3 for i,w in enumerate(NUMBERS_EN)}
    TGT_VOCAB = {"<pad>":0,"<sos>":1,"<eos>":2} | {w:i+3 for i,w in enumerate(NUMBERS_ES)}
    INV_TGT   = {v:k for k,v in TGT_VOCAB.items()}

    def encode(sentence, vocab):
        return [vocab["<sos>"]] + [vocab[w] for w in sentence.split()] + [vocab["<eos>"]]

    pairs = [(e, s) for e, s in zip(NUMBERS_EN, NUMBERS_ES)]
    random.shuffle(pairs)

    model = Seq2SeqTransformer(
        src_vocab=len(SRC_VOCAB), tgt_vocab=len(TGT_VOCAB),
        d_model=64, num_heads=4, num_layers=2, d_ff=128,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-9)
    criterion = LabelSmoothingLoss(len(TGT_VOCAB), pad_idx=0)

    print("\n🧠 Training Seq2Seq Transformer (toy demo)...\n")
    for epoch in range(200):
        model.train()
        total_loss = 0
        random.shuffle(pairs)
        for en, es in pairs:
            src = torch.tensor([encode(en, SRC_VOCAB)])
            tgt_full = torch.tensor([encode(es, TGT_VOCAB)])
            tgt_in  = tgt_full[:, :-1]
            tgt_out = tgt_full[:, 1:]

            logits, _ = model(src, tgt_in)
            loss = criterion(logits, tgt_out)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1:3d} | Loss: {total_loss/len(pairs):.4f}")

    print("\n📊 Inference with beam search:")
    model.eval()
    for en, expected_es in pairs[:5]:
        src = torch.tensor([encode(en, SRC_VOCAB)])
        tokens = model.beam_search(src, sos_idx=1, eos_idx=2, beam_size=3)
        pred = " ".join(INV_TGT.get(t, "?") for t in tokens if t not in (0, 1, 2))
        print(f"  EN: {en:8s} → ES: {pred:12s}  (expected: {expected_es})")


if __name__ == "__main__":
    import sys
    if "--train" in sys.argv or "--demo" in sys.argv:
        demo_train()
    else:
        print("Usage: python ml_scratch.py --demo")
        print("This module shows the Seq2Seq Transformer built from scratch.")
        print("For production translation, the FastAPI server uses Helsinki-NLP models.")
