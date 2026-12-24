# llm-of-life

Building a language model (decoder-only Transformer / GPT) **from scratch** step by step using Python and PyTorch.

> **Status:** Work in progress — currently building the core components (tokenizer, baseline bigram model, causal self-attention, and multi-head attention).

## Project Structure

```text
mini-gpt/
├── main.py              # Data loading, training loop, and text generation
├── data/
│   └── input.txt        # Training text corpus (ignored by git)
└── src/
    ├── tokenizer.py     # Character-level tokenizer (CharTokenizer)
    ├── model.py         # Baseline BigramModel
    └── attention.py     # Causal Self-Attention (Head) and MultiHeadAttention
```

## Setup

1. Create and activate a virtual environment (Windows PowerShell):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install PyTorch (example for CUDA-enabled GPU):

   ```powershell
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```

3. Place your training text file at `data/input.txt` (e.g., Tiny Shakespeare or any plain text corpus).

## Usage

Run training and text generation:

```powershell
python main.py
```

Run the standalone Multi-Head Attention sanity check:

```powershell
python src/attention.py
```

## Progress

- [x] Character-level tokenizer (`CharTokenizer`)
- [x] Train/validation split and batch sampling (`get_batch`)
- [x] Baseline `BigramModel`, `AdamW` training loop, and `generate`
- [x] Causal Self-Attention (`Head`) and `MultiHeadAttention`
- [ ] Transformer Block (Feed-Forward MLP, LayerNorm, residual connections)
- [ ] Full GPT model with token and positional embeddings
- [ ] GPU (`cuda`) training and validation loss tracking
