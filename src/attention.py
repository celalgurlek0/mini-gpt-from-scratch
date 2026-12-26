import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class MultiHeadAttention(nn.Module):
    """Tüm dikkat kafalarını (heads) Python döngüsü olmadan tek 4D tensörde
    (B, num_heads, T, head_size) paralel hesaplayan vektörleştirilmiş Multi-Head Attention.
    """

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

        # Q, K, V'yi her kafa için ayrı ayrı değil tek bir matris çarpımıyla üret
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        if not self.use_flash:
            self.register_buffer(
                "tril",
                torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
            )

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape

        # (B, T, 3 * C) -> 3 adet (B, T, C)
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        # (B, T, C) -> (B, T, num_heads, head_size) -> (B, num_heads, T, head_size)
        q = q.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_size).transpose(1, 2)

        if self.use_flash:
            # Flash / Memory-Efficient Attention (CUDA'da tek bir birleşik kernel)
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=True,
            )
        else:
            # Açık 4D matris çarpımı (aynı matematik, eğitim/inceleme amaçlı)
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
