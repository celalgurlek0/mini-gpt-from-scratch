class CharTokenizer:
    def __init__(self, text: str):
      
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)

        self.char_to_id = {ch: i for i, ch in enumerate(self.chars)}
        self.id_to_char = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, s: str) -> list[int]:
        return [self.char_to_id[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join([self.id_to_char[i] for i in ids])
