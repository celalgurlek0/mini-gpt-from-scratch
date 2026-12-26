from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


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


class BPETokenizer:
    """Türkçe metin üzerinde sıfırdan eğitilebilen Byte-Level BPE tokenizer.
    Ham UTF-8 byte alfabesi (256 byte) içerdiği için hiçbir karakterde <UNK> hatası vermez.
    """

    EOS_TOKEN = "<|endoftext|>"

    def __init__(self, tokenizer: Tokenizer):
        self._tokenizer = tokenizer

    @classmethod
    def train(cls, files: str | Path | list[str | Path], vocab_size: int = 2048) -> "BPETokenizer":
        if isinstance(files, (str, Path)):
            file_list = [str(files)]
        else:
            file_list = [str(f) for f in files]

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=[cls.EOS_TOKEN],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train(files=file_list, trainer=trainer)
        return cls(tok)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(str(p))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls(Tokenizer.from_file(str(path)))

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    @property
    def eos_id(self) -> int:
        return self._tokenizer.token_to_id(self.EOS_TOKEN)

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=True)

    def split_pieces(self, text: str) -> list[str]:
        """Metnin hangi alt-kelime (token) parçalarına bölündüğünü incelemek için."""
        ids = self.encode(text)
        return [self._tokenizer.decode([i]) for i in ids]
