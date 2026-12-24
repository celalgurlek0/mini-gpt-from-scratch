import torch
import torch.nn.functional as F

class BigramModel(torch.nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self._dictionary = torch.nn.Embedding(vocab_size, vocab_size)

    def forward(
            self, x: torch.Tensor, 
            target: torch.Tensor | None = None
        ) -> {torch.tensor, torch.Tensor | None}:
        logits = self._dictionary(x)

        if target is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            target = target.view(B * T) 
            
            loss = F.cross_entropy(logits, target)

        return logits, loss
