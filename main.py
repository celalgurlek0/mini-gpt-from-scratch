from src.tokenizer import CharTokenizer
from src.model import BigramModel

import torch

BLOCK_SIZE = 8
BATCH_SIZE = 4
N = 1e-2

def main():
    with open("data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    print(f"Toplam karakter sayısı: {len(text)}")
    print(f"Alfabe boyutu (vocab_size): {tokenizer.vocab_size}")
    print(f"Karakterler: {''.join(tokenizer.chars)!r}")

    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split_idx = int(0.9 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]
    print(f"\nEğitim verisi: {len(train_data)} | Doğrulama verisi: {len(val_data)}")

    model = BigramModel(tokenizer.vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=N)

    for step in range(5000):
        x, y = get_batch(train_data)
        
        logits, loss = model(x, y)
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % 500 == 0:
            print(f"Adım {step:4d} | Loss: {loss.item():.4f}")

    print("\n--- Üretilen Metin ---")
    
    context = torch.zeros((1, 1), dtype=torch.long)
    
    generated_ids = model.generate(context, max_new_tokens=300)[0].tolist()
    print(tokenizer.decode(generated_ids))


def get_batch(data: torch.Tensor):
    indexes = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([data[i : i + BLOCK_SIZE] for i in indexes])
    y = torch.stack([data[i + 1 : i + BLOCK_SIZE + 1] for i in indexes])

    return x, y

if __name__ == "__main__":
    main()

