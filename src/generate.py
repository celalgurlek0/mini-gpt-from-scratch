import sys
import torch
from src.tokenizer import BPETokenizer, CharTokenizer
from src.model import MiniGPT, ModelConfig

DEFAULT_CHECKPOINT_PATH = "weights/mini_koprulu.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    # Kullanım: python -m src.generate  veya  python -m src.generate weights/base_ia.pt
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CHECKPOINT_PATH
    print(f"Model yükleniyor: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)

    if "tokenizer_path" in checkpoint:
        tokenizer = BPETokenizer.load(checkpoint["tokenizer_path"])
        default_start = tokenizer.eos_id
    else:
        tokenizer = CharTokenizer("".join(checkpoint["chars"]))
        default_start = 0

    config = ModelConfig(**checkpoint["config"])
    model = MiniGPT(config).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    prompt = input("Başlangıç metni (boş bırakılabilir): ")
    if prompt:
        if isinstance(tokenizer, BPETokenizer):
            encoded = tokenizer.encode(prompt)
        else:
            encoded = [tokenizer.char_to_id[c] for c in prompt if c in tokenizer.char_to_id]
    else:
        encoded = []

    if encoded:
        context = torch.tensor([encoded], dtype=torch.long, device=DEVICE)
    else:
        context = torch.tensor([[default_start]], dtype=torch.long, device=DEVICE)

    generated_ids = model.generate(
        context,
        max_new_tokens=200,
        temperature=0.8,
        top_k=40,
        repetition_penalty=1.15,
    )[0].tolist()

    print("\n--- Üretilen Metin ---\n")
    print(tokenizer.decode(generated_ids))


if __name__ == "__main__":
    main()
