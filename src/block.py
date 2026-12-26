import torch
import torch.nn as nn
import torch.nn.functional as F
from src.attention import MultiHeadAttention


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Llama / Qwen / Gemma standardı).
    LayerNorm'daki ortalama çıkarma ve bias adımını atlayarak daha hızlı ve temiz normalizasyon yapar.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # bfloat16'da kare alma sırasında taşma olmaması için float32'de norm hesapla
        norm_x = x.float()
        rms = torch.rsqrt(norm_x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm_x * rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    """Kapılı Feed-Forward ağı: (SiLU(x @ W_gate) * (x @ W_up)) @ W_down.
    Klasik 2 matrisli GELU MLP yerine 3 matris kullanır; parametre sayısını dengede
    tutmak için gizli boyut (8/3) * n_embd alınır (64'ün katına yuvarlanır).
    """

    def __init__(self, n_embd: int, dropout: float = 0.2):
        super().__init__()
        raw_hidden = int((8 / 3) * n_embd)
        # GPU Tensor Core hizalaması için 64'ün katına yuvarla (küçük testlerde min 8)
        multiple = 64 if n_embd >= 64 else 8
        hidden_dim = ((raw_hidden + multiple - 1) // multiple) * multiple

        self.w_gate = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w_up = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.dropout(self.w_down(gated))


class Block(nn.Module):
    """Pre-RMSNorm + RoPE Multi-Head Attention + SwiGLU Transformer Bloğu."""

    def __init__(self, n_embd: int, num_heads: int, block_size: int, dropout: float = 0.2):
        super().__init__()
        self.sa = MultiHeadAttention(
            num_heads=num_heads, n_embd=n_embd, block_size=block_size, dropout=dropout
        )
        self.ffwd = SwiGLU(n_embd=n_embd, dropout=dropout)
        self.ln1 = RMSNorm(n_embd)
        self.ln2 = RMSNorm(n_embd)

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
