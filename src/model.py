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

    def generate(self, idx: torch.Tensor, max_new_tokens: int):
    
        for _ in range(max_new_tokens):
            logits, _ = self(idx) #(B, T, C)
            logits = logits[:, -1, :] # (B, C)

            probs = F.softmax(logits, dim=-1) # Boyut: (B, C)
            idx_next = torch.multinomial(probs, num_samples=1) # Boyut: (B, 1)

            idx = torch.cat((idx, idx_next), dim=1)

        return idx

