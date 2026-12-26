"""2. AŞAMA (Fine-Tuning — Mini-Köprülü):
1. aşamada İslam Ansiklopedisi ile eğitilen Base Model'i (weights/base_ia.pt) ve
aynı BPE tokenizer'ı yükler; düşük learning rate ve %80 Köprülü + %20 İA karışımı
(replay) ile modeli Fuad Köprülü üslubuna ince ayarlar (weights/mini_koprulu.pt).
"""

import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict

import torch
from src.tokenizer import BPETokenizer
from src.model import MiniGPT, ModelConfig

BASE_CHECKPOINT_PATH = "weights/base_ia.pt"
KOPRULU_DATA_PATH = "data/koprulu.txt"
REPLAY_DATA_PATH = "data/islam_ansiklopedisi.txt"
OUTPUT_CHECKPOINT_PATH = "weights/mini_koprulu.pt"

# Fine-tuning hiperparametreleri (Pretrain'e göre 10x düşük LR, daha az adım)
BATCH_SIZE = 32
GRAD_ACCUM_STEPS = 2
REPLAY_RATIO = 0.20     # Her batch'in %20'si İA'dan (genel bilgiyi unutmamak için)
DROPOUT = 0.2           # Fine-tuning'de ezberlemeyi önlemek için biraz daha yüksek dropout
LEARNING_RATE = 3e-5    # Pretrain (3e-4) hızının 1/10'u
MIN_LR = 3e-6
WARMUP_STEPS = 40
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
MAX_STEPS = 600
EVAL_INTERVAL = 50
EVAL_ITERS = 30

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_BF16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()


def get_batch(data: torch.Tensor, block_size: int, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.arange(block_size)
    indexes = torch.randint(len(data) - block_size, (batch_size,))
    idx_matrix = indexes[:, None] + offsets[None, :]
    x = data[idx_matrix].to(DEVICE, non_blocking=True)
    y = data[idx_matrix + 1].to(DEVICE, non_blocking=True)
    return x, y


def get_mixed_batch(
    koprulu_data: torch.Tensor,
    replay_data: torch.Tensor | None,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """%80 Köprülü + %20 İslam Ansiklopedisi karışık batch üretir."""
    if replay_data is None or REPLAY_RATIO <= 0:
        return get_batch(koprulu_data, block_size, BATCH_SIZE)

    n_replay = max(1, int(BATCH_SIZE * REPLAY_RATIO))
    n_koprulu = BATCH_SIZE - n_replay

    xk, yk = get_batch(koprulu_data, block_size, n_koprulu)
    xr, yr = get_batch(replay_data, block_size, n_replay)
    return torch.cat([xk, xr], dim=0), torch.cat([yk, yr], dim=0)


def get_lr(step: int) -> float:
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
    model: MiniGPT,
    splits: dict[str, torch.Tensor],
    block_size: int,
) -> dict[str, float]:
    out = {}
    model.eval()
    for name, split in splits.items():
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split, block_size, BATCH_SIZE)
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

    if not os.path.exists(BASE_CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Önce 1. aşamayı (python -m src.train) çalıştırın. Bulunamadı: {BASE_CHECKPOINT_PATH}"
        )

    # 1) Base Model checkpoint'ini ve AYNI tokenizer'ı yükle
    checkpoint = torch.load(BASE_CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
    tokenizer_path = checkpoint["tokenizer_path"]
    tokenizer = BPETokenizer.load(tokenizer_path)

    cfg_dict = dict(checkpoint["config"])
    cfg_dict["dropout"] = DROPOUT
    config = ModelConfig(**cfg_dict)
    block_size = config.block_size

    model = MiniGPT(config).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    param_count = sum(p.numel() for p in model.parameters())
    print(
        f"Base Model yüklendi: {BASE_CHECKPOINT_PATH} | "
        f"Parametre: {param_count:,} | Vocab: {tokenizer.vocab_size:,} | Block: {block_size}"
    )

    # 2) Köprülü verisini AYNI tokenizer ile kodla
    with open(KOPRULU_DATA_PATH, "r", encoding="utf-8") as f:
        koprulu_text = f.read()
    koprulu_ids = torch.tensor(tokenizer.encode(koprulu_text), dtype=torch.long)
    k_split = int(0.9 * len(koprulu_ids))
    koprulu_train = koprulu_ids[:k_split]
    koprulu_val = koprulu_ids[k_split:]
    print(f"Köprülü -> Train: {len(koprulu_train):,} token | Val: {len(koprulu_val):,} token")

    # 3) Unutmayı (catastrophic forgetting) önlemek için İA replay verisi
    replay_train = None
    replay_val = None
    if os.path.exists(REPLAY_DATA_PATH) and REPLAY_RATIO > 0:
        with open(REPLAY_DATA_PATH, "r", encoding="utf-8") as f:
            # Replay için baştan ~4M karakter yeterli (hızlı yükleme)
            ia_sample = f.read(4_000_000)
        ia_ids = torch.tensor(tokenizer.encode(ia_sample), dtype=torch.long)
        ia_split = int(0.9 * len(ia_ids))
        replay_train = ia_ids[:ia_split]
        replay_val = ia_ids[ia_split:]
        print(f"Replay (İA %{int(REPLAY_RATIO*100)}) -> Train: {len(replay_train):,} token")

    eval_splits = {"k_train": koprulu_train, "k_val": koprulu_val}
    if replay_val is not None:
        eval_splits["ia_val"] = replay_val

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
            losses = estimate_loss(model, eval_splits, block_size)
            elapsed = time.perf_counter() - t_start
            ia_str = f" | İA Val: {losses['ia_val']:.4f}" if "ia_val" in losses else ""
            print(
                f"Adım {step:4d}/{MAX_STEPS} | Köprülü Train: {losses['k_train']:.4f} | "
                f"Köprülü Val: {losses['k_val']:.4f}{ia_str} | LR: {lr:.2e} | Süre: {elapsed:5.1f}s"
            )
            if losses["k_val"] < best_val_loss:
                best_val_loss = losses["k_val"]
                os.makedirs(os.path.dirname(OUTPUT_CHECKPOINT_PATH), exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": asdict(config),
                        "tokenizer_path": tokenizer_path,
                    },
                    OUTPUT_CHECKPOINT_PATH,
                )
                print(f"  -> Yeni en iyi Mini-Köprülü kaydedildi ({best_val_loss:.4f})")

        optimizer.zero_grad(set_to_none=True)
        for _ in range(GRAD_ACCUM_STEPS):
            x, y = get_mixed_batch(koprulu_train, replay_train, block_size)
            with get_autocast():
                _, loss = model(x, y)
                loss = loss / GRAD_ACCUM_STEPS
            loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()


if __name__ == "__main__":
    main()
