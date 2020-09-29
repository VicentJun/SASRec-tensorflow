import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def positional_encoding(maxlen, d_model, device=None):
    pe = torch.zeros(maxlen, d_model)
    position = torch.arange(0, maxlen, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    if device is not None:
        pe = pe.to(device)
    return pe


class EmbeddingLayer(nn.Module):
    def __init__(self, vocab_size, embed_dim, zero_pad=True, scale=True):
        super(EmbeddingLayer, self).__init__()
        padding_idx = 0 if zero_pad else None
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.scale = scale

    def forward(self, x):
        out = self.emb(x)
        if self.scale:
            out = out * (self.emb.embedding_dim ** 0.5)
        return out


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.2):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.linear1(x)
        out = F.relu(out)
        out = self.dropout(out)
        out = self.linear2(out)
        out = self.dropout(out)
        return out


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super(TransformerBlock, self).__init__()
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        # x: (batch, seq, d_model) -> need (seq, batch, d_model) for nn.MultiheadAttention
        x_t = x.transpose(0, 1)
        attn_out, _ = self.attn(x_t, x_t, x_t, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        attn_out = attn_out.transpose(0, 1)
        x = x + self.dropout(attn_out)
        x = self.norm1(x)

        ff_out = self.ff(x)
        x = x + self.dropout(ff_out)
        x = self.norm2(x)
        return x

