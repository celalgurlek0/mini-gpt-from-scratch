import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):

    def __init__(self, n_embd: int, head_size: int, block_size: int):
        super().__init__()
        self.head_size = head_size

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        k: torch.Tensor = self.key(x)
        q: torch.Tensor = self.query(x)
        v: torch.Tensor = self.value(x)

        #(B, T, T)
        scores: torch.Tensor = q @ k.transpose(-2, -1) * (self.head_size ** -0.5)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        #(B, T, T)
        weights = F.softmax(scores, dim=-1)
        #(B, T, head_size)
        z = weights @ v

        return z


class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads: int, n_embd: int, block_size: int):
        super().__init__()
        assert n_embd % num_heads == 0, "n_embd, num_heads sayısına tam bölünmelidir."
        head_size = n_embd // num_heads

        self.heads = nn.ModuleList(
            [Head(n_embd=n_embd, head_size=head_size, block_size=block_size) for _ in range(num_heads)]
        )

        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return out


if __name__ == "__main__":
    B, T, n_embd, num_heads = 2, 4, 8, 2
    block_size = 8

    mha = MultiHeadAttention(num_heads=num_heads, n_embd=n_embd, block_size=block_size)
    x = torch.randn(B, T, n_embd)

    out = mha(x)
    print(f"Girdi şekli: {x.shape}")
    print(f"Çıktı şekli: {out.shape}")  # Beklenen: torch.Size([2, 4, 8])
