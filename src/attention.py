import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor

class Head(nn.Module):

    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float = 0.2):
        super().__init__()
        self.head_size = head_size

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.dropout = nn.Dropout(dropout)

        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape

        k: Tensor = self.key(x)
        q: Tensor = self.query(x)
        v: Tensor = self.value(x)

        #(B, T, T)
        scores: Tensor = q @ k.transpose(-2, -1) * (self.head_size ** -0.5)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        #(B, T, T)
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        #(B, T, head_size)
        z = weights @ v

        return z


class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads: int, n_embd: int, block_size: int, dropout: float = 0.2):
        super().__init__()
        assert n_embd % num_heads == 0, "n_embd, num_heads sayısına tam bölünmelidir."
        head_size = n_embd // num_heads

        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(num_heads)]
        )

        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x: Tensor) -> Tensor:

        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


if __name__ == "__main__":
    B, T, n_embd, num_heads = 2, 4, 8, 2
    block_size = 8

    mha = MultiHeadAttention(num_heads=num_heads, n_embd=n_embd, block_size=block_size)
    x = torch.randn(B, T, n_embd)

    out = mha(x)
    print(f"Girdi şekli: {x.shape}")
    print(f"Çıktı şekli: {out.shape}")  
