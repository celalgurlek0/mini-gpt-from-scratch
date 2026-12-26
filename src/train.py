import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict

import torch
from src.tokenizer import BPETokenizer
from src.model import MiniGPT, ModelConfig

DATA_PATH = "data/koprulu.txt"
TOKENIZER_PATH = "weights/tokenizer.json"
CHECKPOINT_PATH = "weights/koprulu.pt"

VOCAB_SIZE = 2048     # ~1 MB veri için 2048; 60 MB İslam Ansiklopedisi için 8192 ideal
BLOCK_SIZE = 128      # 128 BPE token ≈ ~450-500 karakter (~70 kelime bağlam!)
BATCH_SIZE = 64
N_EMBD = 192
NUM_HEADS = 6
NUM_LAYERS = 6
DROPOUT = 0.2
LEARNING_RATE = 3e-4
MIN_LR = 3e-5
WARMUP_STEPS = 100
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
MAX_STEPS = 3000
EVAL_INTERVAL = 200
EVAL_ITERS = 50
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_BF16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()

OFFSETS = torch.arange(BLOCK_SIZE)


def get_batch(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    indexes = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    idx_matrix = indexes[:, None] + OFFSETS[None, :]
    x = data[idx_matrix].to(DEVICE, non_blocking=True)
    y = data[idx_matrix + 1].to(DEVICE, non_blocking=True)
    return x, y


def get_lr(step: int) -> float:
    """Lineer warmup ardından Cosine Decay ile öğrenme hızını ayarlar."""
    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS
    if step >= MAX_STEPS:
        return MIN_LR
    progress = (step - WARMUP_STEPS) / (MAX_STEPS - WARMUP_STEPS)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LR + cosine * (LEARNING_RATE - MIN_LR)


def get_autocast():
    if USE_BF16:
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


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
            with get_autocast():
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main():
    torch.manual_seed(42)
    if DEVICE == "cuda":
        torch.set_float32_matmul_precision("high")

    t0 = time.perf_counter()
    tokenizer = BPETokenizer.train(DATA_PATH, vocab_size=VOCAB_SIZE)
    tokenizer.save(TOKENIZER_PATH)

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    token_ids = tokenizer.encode(text)
    ratio = len(text) / len(token_ids)
    print(
        f"BPE Tokenizer hazır ({time.perf_counter() - t0:.2f}s) | "
        f"Vocab: {tokenizer.vocab_size:,} | "
        f"{len(text):,} karakter -> {len(token_ids):,} token ({ratio:.2f}x sıkıştırma)"
    )

    data = torch.tensor(token_ids, dtype=torch.long)
    split_idx = int(0.9 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        n_embd=N_EMBD,
        block_size=BLOCK_SIZE,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    )

    model = MiniGPT(config).to(DEVICE)
    param_count = sum(p.numel() for p in model.parameters())
    dtype_info = "bfloat16" if USE_BF16 else "float32"
    print(f"Cihaz: {DEVICE} ({dtype_info}) | Parametre: {param_count:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        fused=(DEVICE == "cuda"),
    )
    best_val_loss = float("inf")
    t_start = time.perf_counter()

    for step in range(MAX_STEPS):
        lr = get_lr(step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if step % EVAL_INTERVAL == 0 or step == MAX_STEPS - 1:
            losses = estimate_loss(model, train_data, val_data)
            elapsed = time.perf_counter() - t_start
            print(
                f"Adım {step:4d} | Train: {losses['train']:.4f} | Val: {losses['val']:.4f} "
                f"| LR: {lr:.2e} | Süre: {elapsed:5.1f}s"
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": asdict(config),
                        "tokenizer_path": TOKENIZER_PATH,
                    },
                    CHECKPOINT_PATH,
                )
                print(f"  -> Yeni en iyi model kaydedildi ({best_val_loss:.4f})")

        x, y = get_batch(train_data)
        with get_autocast():
            _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()


if __name__ == "__main__":
    main()
