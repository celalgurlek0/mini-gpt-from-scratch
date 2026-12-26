import torch
from src.tokenizer import CharTokenizer
from src.model import MiniGPT, ModelConfig

CHECKPOINT_PATH = "weights/koprulu.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
    tokenizer = CharTokenizer("".join(checkpoint["chars"]))

    config = ModelConfig(**checkpoint["config"])
    model = MiniGPT(config).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    prompt = input("Başlangıç metni (boş bırakılabilir): ")
    encoded = [tokenizer.char_to_id[c] for c in prompt if c in tokenizer.char_to_id]
    if encoded:
        context = torch.tensor([encoded], dtype=torch.long, device=DEVICE)
    else:
        context = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)

    generated_ids = model.generate(
        context,
        max_new_tokens=500,
        temperature=0.8,
        top_k=20,
    )[0].tolist()

    print("\n--- Üretilen Metin ---\n")
    print(tokenizer.decode(generated_ids))


if __name__ == "__main__":
    main()