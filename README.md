# GPTs for Symbolic Tasks

Small GPT-style (decoder-only transformer, nanoGPT-style) language models trained from scratch on two symbolic tasks:

- **`math/`** — arithmetic expressions (`12+35=47`), trained with a three-stage curriculum of progressively harder datasets.
- **`boolean/`** — nested boolean logic expressions (`( True AND False ) OR True = True`).

## Setup

Requires Python with `torch`, `matplotlib`, and `numpy` installed. Scripts import via the `final.` package prefix, so run them as modules from the **parent** directory of this repo:

```bash
cd /path/to/machine_learning   # the directory containing final/
python -m final.math.prompt
```

## Usage

Each task directory has the same layout:

| Script | Purpose |
|---|---|
| `python -m final.<task>.train` | Train a model (saving is opt-in via `SAVE_WEIGHTS`, writes to `*_new.pth`) |
| `python -m final.<task>.evaluation` | Evaluate the committed checkpoint on the held-out test set |
| `python -m final.<task>.prompt` | Interactive REPL — type an expression, the model completes it |

Supporting modules: `model.py` (architecture), `data.py` (datasets/vocab/batching), `checkpoint.py` (load/save weights + vocab), `util/` (tokenizers, model-size presets, dataset generators).

## Results

Committed checkpoints use the `xl_model` preset. Seeded accuracy against them: **math 0.935** (best on `+`, weakest on `*`), **boolean 0.924**. Full breakdowns by model size, tokenizer, and operator/depth are in each task's `results.txt`. Key finding: the positional-digit tokenizer with zero-padding (`123` → `H1 T2 U3`) substantially outperforms character tokenization on math.

## Tests

```bash
python -m unittest final.math.util.tokenizer
```

Note: if torch aborts with a "libomp.dylib already initialized" error, prefix commands with `KMP_DUPLICATE_LIB_OK=TRUE`.
