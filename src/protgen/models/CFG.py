import numpy as np
from torch import nn
import torch
import torch.nn.functional as F
import math
def attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = F.softmax(scores, dim = -1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super(MultiHeadedAttention, self).__init__()
        self.d_k = d_model // h
        self.h = h
        self.linears = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(4)])
        self.attn = None # store the attention maps
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        nbatches = query.size(0)
        query, key, value = [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2) for l, x in zip(self.linears, (query, key, value))]
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)

class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super(PositionWiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super(DecoderLayer, self).__init__()
        self.self_attn = MultiHeadedAttention(num_heads, d_model, dropout)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask):
        attn_output = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        return x

#The CFG which is the transformer but have an additional label embedding taht is added to the input sequence
class CFG(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout, num_layers, vocab_size, num_classes, device):
        super(CFG, self).__init__()
        self.num_classes = num_classes
        self.null = num_classes - 1 # Define the null class
        self.linear = nn.Linear(d_model, vocab_size)
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.label_embedding = nn.Embedding(num_classes + 1, d_model)
        self.positional_encoding = nn.Embedding(130, d_model)
        self.dropout = nn.Dropout(dropout)
        self.decode_layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.causal_mask = torch.tril(torch.ones(130, 130, dtype=torch.bool)).to(device)

    def forward(self, x,y):
        length = x.size(1) + 1
        label = self.label_embedding(y).unsqueeze(1)
        x = torch.cat([label, self.embedding(x)], dim=1)
        mask = self.causal_mask[:length, :length]
        positions = self.positional_encoding.weight[:length]
        x = self.dropout(x + positions)
        for layer in self.decode_layers:
            x = layer(x, mask)
        x = x[:, 1:, :]
        x = self.linear(x)
        return x
    