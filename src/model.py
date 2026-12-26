import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.block import Block, RMSNorm


@dataclass
class ModelConfig:
    vocab_size: int
    n_embd: int
    block_size: int
    num_heads: int
    num_layers: int
    dropout: float = 0.2


class MiniGPT(nn.Module):
    """Modern Llama/Qwen tarzı Decoder-Only Transformer:
    - RoPE (konum bilgisi dikkat katmanında, ayrıca position_embedding yok)
    - RMSNorm + SwiGLU blokları
    - Weight Tying (giriş embedding ve çıkış lm_head aynı ağırlık matrisini paylaşır)
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.block_size = config.block_size

        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        self.emb_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.Sequential(
            *[
                Block(
                    n_embd=config.n_embd,
                    num_heads=config.num_heads,
                    block_size=config.block_size,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )

        self.ln_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight Tying: token embedding ve çıkış başlığı aynı matrisi paylaşır
        self.token_embedding_table.weight = self.lm_head.weight

        # Modern Transformer ağırlık başlangıcı (derin residual akışı stabilize eder)
        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2 * config.num_layers)
        for name, param in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(param, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = self.emb_dropout(self.token_embedding_table(idx))  # (B, T, n_embd)
        x = self.blocks(x)                                     # (B, T, n_embd)
        x = self.ln_f(x)                                       # (B, T, n_embd)
        logits = self.lm_head(x)                               # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 40,
        repetition_penalty: float = 1.15,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]  # (B, vocab_size)

            # Yakın geçmişte kullanılan token'ların tekrar olasılığını yumuşakça düşür
            if repetition_penalty != 1.0:
                for b in range(idx.size(0)):
                    seen = torch.unique(idx_cond[b])
                    scores = logits[b, seen]
                    logits[b, seen] = torch.where(
                        scores > 0,
                        scores / repetition_penalty,
                        scores * repetition_penalty,
                    )

            logits = logits / temperature

            if top_k is not None:
                top_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < top_values[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
