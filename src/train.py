import os
import torch
from src.tokenizer import CharTokenizer
from src.model import MiniGPT, ModelConfig

from dataclasses import asdict

BLOCK_SIZE = 128
BATCH_SIZE = 64
N_EMBD = 192
NUM_HEADS = 6
NUM_LAYERS = 6
DROPOUT = 0.2
LEARNING_RATE = 3e-4
MAX_STEPS = 5000
EVAL_INTERVAL = 250
EVAL_ITERS = 50
CHECKPOINT_PATH = "weights/koprulu.pt"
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

    with open("data/koprulu.txt", "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split_idx = int(0.9 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    config = ModelConfig(
        vocab_size = tokenizer.vocab_size,
        n_embd = N_EMBD,
        block_size = BLOCK_SIZE,
        num_heads = NUM_HEADS,
        num_layers = NUM_LAYERS,
        dropout = DROPOUT
    )

    model = MiniGPT(config).to(DEVICE)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Cihaz: {DEVICE} | Alfabe: {tokenizer.vocab_size} | Parametre: {param_count:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    best_val_loss = float("inf")

    for step in range(MAX_STEPS):
        if step % EVAL_INTERVAL == 0 or step == MAX_STEPS - 1:
            losses = estimate_loss(model, train_data, val_data)
            print(
                f"Adım {step:4d} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f}"
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": asdict(config),
                        "chars": tokenizer.chars,
                    },
                    CHECKPOINT_PATH,
                )
                print(f"  -> Yeni en iyi model kaydedildi ({best_val_loss:.4f})")

        x, y = get_batch(train_data)
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


if __name__ == "__main__":
    main()