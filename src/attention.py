import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def precompute_rope_cache(
    block_size: int, head_size: int, base: float = 10000.0
) -> tuple[Tensor, Tensor]:
    """RoPE (Rotary Positional Embedding) için cos ve sin dönüş tablolarını önceden hesaplar.
    Dönüş şekli: (1, 1, block_size, head_size // 2)
    """
    assert head_size % 2 == 0, "RoPE için head_size çift sayı olmalıdır."
    half = head_size // 2
    # theta_i = 10000^(-2i / head_size)
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    positions = torch.arange(block_size, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # (block_size, half)
    cos = angles.cos().view(1, 1, block_size, half)
    sin = angles.sin().view(1, 1, block_size, half)
    return cos, sin


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Q veya K tensörüne 2D döner konum kodlaması uygular.
    x şekli: (B, num_heads, T, head_size)
    """
    T = x.size(2)
    # Vektörü iki yarıya bölüp (x1, x2) çiftlerini açı kadar döndür
    x1, x2 = x.chunk(2, dim=-1)
    c = cos[:, :, :T, :].to(dtype=x.dtype)
    s = sin[:, :, :T, :].to(dtype=x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class MultiHeadAttention(nn.Module):
    """RoPE + 4D vektörleştirilmiş Flash Multi-Head Attention (Llama / Qwen mimarisi)."""

    def __init__(
        self,
        num_heads: int,
        n_embd: int,
        block_size: int,
        dropout: float = 0.2,
        use_flash: bool = True,
    ):
        super().__init__()
        assert n_embd % num_heads == 0, "n_embd, num_heads sayısına tam bölünmelidir."

        self.num_heads = num_heads
        self.head_size = n_embd // num_heads
        self.dropout_p = dropout
        self.use_flash = use_flash

        # Modern LLM standardı: bias=False
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        cos, sin = precompute_rope_cache(block_size, self.head_size)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        if not self.use_flash:
            self.register_buffer(
                "tril",
                torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
                persistent=False,
            )

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape

        # (B, T, 3 * C) -> 3 adet (B, T, C)
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        # (B, T, C) -> (B, num_heads, T, head_size)
        q = q.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_size).transpose(1, 2)

        # RoPE sadece Q ve K'ya uygulanır (V içerik taşır, döndürülmez)
        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)

        if self.use_flash:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=True,
            )
        else:
            scores = (q @ k.transpose(-2, -1)) * (self.head_size ** -0.5)
            scores = scores.masked_fill(self.tril[:, :, :T, :T] == 0, float("-inf"))
            weights = F.softmax(scores, dim=-1)
            weights = self.attn_dropout(weights)
            out = weights @ v

        # (B, num_heads, T, head_size) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.proj(out))
        return out


if __name__ == "__main__":
    B, T, n_embd, num_heads = 2, 4, 8, 2
    block_size = 8

    mha = MultiHeadAttention(num_heads=num_heads, n_embd=n_embd, block_size=block_size)
    x = torch.randn(B, T, n_embd)

    out = mha(x)
    print(f"Girdi şekli: {x.shape}")
    print(f"Çıktı şekli: {out.shape}")  # Beklenen: torch.Size([2, 4, 8])
