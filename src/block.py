import torch
import torch.nn as nn
from src.attention import MultiHeadAttention


class FeedForward(nn.Module):

    def __init__(self, n_embd: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):

    def __init__(self, n_embd: int, num_heads: int, block_size: int, dropout: float = 0.2):
        super().__init__()
        self.sa = MultiHeadAttention(
            num_heads=num_heads, n_embd=n_embd, block_size=block_size, dropout=dropout
        )
        self.ffwd = FeedForward(n_embd=n_embd, dropout=dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


if __name__ == "__main__":
    B, T, n_embd, num_heads = 2, 4, 8, 2
    block_size = 8

    block = Block(n_embd=n_embd, num_heads=num_heads, block_size=block_size)
    x = torch.randn(B, T, n_embd)

    out = block(x)
    print(f"Girdi şekli: {x.shape}")
    print(f"Çıktı şekli: {out.shape}") 
