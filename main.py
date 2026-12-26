import os
import torch
from src.tokenizer import CharTokenizer
from src.model import MiniGPT

# Hiperparametreler
BLOCK_SIZE = 64       # Modelin geriye dönük bakabildiği karakter sayısı
BATCH_SIZE = 32       # Her adımda paralel işlenen cümle sayısı
N_EMBD = 64           # Her karakterin anlam vektörü boyutu
NUM_HEADS = 4         # Multi-Head Attention kafa sayısı (64 / 4 = 16 head_size)
NUM_LAYERS = 4        # Üst üste dizilen Transformer bloğu sayısı
DROPOUT = 0.2         # Overfitting önlemek için dropout oranı
LEARNING_RATE = 1e-3  # Öğrenme hızı
MAX_STEPS = 3000      # Eğitim adım sayısı
EVAL_INTERVAL = 300   # Kaç adımda bir rapor yazdırılacağı
EVAL_ITERS = 50       # Ortalama loss ölçümü için kaç paket test edileceği
CHECKPOINT_PATH = "weights/checkpoint.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_batch(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    indexes = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([data[i : i + BLOCK_SIZE] for i in indexes])
    y = torch.stack([data[i + 1 : i + BLOCK_SIZE + 1] for i in indexes])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def estimate_loss(
    model: MiniGPT, train_data: torch.Tensor, val_data: torch.Tensor
) -> dict[str, float]:
    out = {}
    model.eval()
    for name, split in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main():
    torch.manual_seed(42)

    with open("data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split_idx = int(0.9 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    config = {
        "vocab_size": tokenizer.vocab_size,
        "n_embd": N_EMBD,
        "block_size": BLOCK_SIZE,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
    }
    model = MiniGPT(**config).to(DEVICE)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Cihaz: {DEVICE} | Toplam Parametre: {param_count:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for step in range(MAX_STEPS):
        if step % EVAL_INTERVAL == 0 or step == MAX_STEPS - 1:
            losses = estimate_loss(model, train_data, val_data)
            print(
                f"Adım {step:4d} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f}"
            )

        x, y = get_batch(train_data)
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    torch.save(
        {
            "chars": tokenizer.chars,
            "config": config,
            "model_state_dict": model.state_dict(),
        },
        CHECKPOINT_PATH,
    )
    print(f"\nModel kaydedildi: {CHECKPOINT_PATH}")

    print("\n--- MiniGPT Çıktısı ---")
    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
    generated_ids = model.generate(context, max_new_tokens=500)[0].tolist()
    print(tokenizer.decode(generated_ids))


if __name__ == "__main__":
    main()