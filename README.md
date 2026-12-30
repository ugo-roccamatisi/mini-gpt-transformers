# Transformers: a mini-GPT from scratch

Deep learning lab in PyTorch: implementing a small character-level causal GPT and training it on Tiny Shakespeare, and running controlled ablations. The code to fine-tune a pre-trained GPT-2 with Hugging Face is also included, but it has not been run with the real GPT-2 weights yet.

**Report (in French, 3 pages): [report/report_mini_gpt.pdf](report/report_mini_gpt.pdf)**

![Ablations of the mini-GPT: validation curves and effect of each change](docs/ablations.png)

## Highlights

- **Attention built step by step**: a naive single-head causal self-attention, then the vectorized multi-head version, checked against each other (difference 1e-7) and against a causality test (future tokens have exactly zero effect on past logits).
- **Full GPT**: token and position embeddings, pre-norm Transformer blocks, autoregressive generation with temperature and greedy decoding.
- **Ablations, one parameter at a time**: learning rate, depth, number of heads, context length and dropout. Within 300 iterations, what speeds up learning (learning rate, short context, no dropout) matters far more than capacity.
- **Fine-tuning GPT-2** (Part B, prepared but not yet run with the real weights): dataset preparation with the BPE tokenizer, Hugging Face `Trainer`, and losses converted to bits per character to compare fairly with the character-level model.

## Ablation results

| Change | Validation loss | Gap to reference |
|---|---:|---:|
| reference (4 layers, 4 heads, context 128, lr 1e-3) | 2.305 | |
| lr 3e-4 | 2.479 | +0.17 |
| depth 1 | 2.429 | +0.12 |
| depth 8 | 2.231 | −0.07 |
| 1 head | 2.220 | −0.09 |
| 8 heads | 2.313 | +0.01 |
| context 16 | 2.212 | −0.09 |
| dropout 0 | 2.239 | −0.07 |

After 300 iterations the models are only just leaving the bigram plateau, so these gaps mostly reflect how fast each configuration learns rather than its final quality (detailed analysis in the notebook).

## Repository layout

```text
.
├── mini_gpt_transformers.ipynb   # the lab
├── tinyshakespeare.txt           # corpus (downloaded again if missing)
├── report/                       # Report (PDF, in French)
├── docs/                         # Figures used in this README
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
jupyter notebook mini_gpt_transformers.ipynb
```

The ablation runs are saved locally in `abl_cache/` and reloaded if the kernel restarts. Part B is meant for Colab or a machine with a GPU. In the saved run, the Hugging Face Hub was not reachable, so Part B was validated end to end with a small random GPT-2 and a local tokenizer rather than executed with the pre-trained weights.

## Data

Tiny Shakespeare, from the [karpathy/char-rnn](https://github.com/karpathy/char-rnn) repository.

## Context

Lab of the deep learning course at Centrale Lille. The lab statement and starter code were provided by the teaching staff; the implementation, experiments and analysis are my own. More on my [portfolio](https://ugo-roccamatisi.github.io).
