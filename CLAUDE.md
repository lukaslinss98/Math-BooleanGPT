# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A university ML course project training small GPT-style (decoder-only transformer, nanoGPT-style) language models from scratch to learn two symbolic tasks:

- `math/` — arithmetic expressions (`12+35=47`), trained with curriculum learning over three progressively harder dataset stages.
- `boolean/` — boolean logic expressions, trained on generated datasets of varying operator depth.

Each task directory is a self-contained, near-identical pipeline with model, training, evaluation, and inference cleanly separated into mirrored modules. Changes to one task often need mirroring in the other.

## Running scripts

**Critical:** every script imports via the `final.` package prefix (e.g. `from final.math.model import GPTLanguageModel`). This only resolves if the parent of this repo directory (i.e. `machine_learning/`, the directory containing `final/`) is on `PYTHONPATH`. Run scripts as modules from `machine_learning/`:

```bash
cd /Users/lukas/dev/machine_learning
python -m final.math.train
python -m final.math.evaluation
python -m final.math.prompt
python -m final.boolean.train
python -m final.boolean.evaluation
python -m final.boolean.prompt
```

All file paths in these modules are anchored to `Path(__file__)`, so the current working directory does not matter. (Exception: the dataset generator scripts under `math/datasets/*/` and `boolean/data/*/` still write bare filenames into cwd and must be run from their own directory.)

There is no requirements.txt/pyproject.toml — dependencies (`torch`, `matplotlib`, `numpy`) must already be installed in the active environment. If imports abort with an OpenMP "libomp.dylib already initialized" error, run with `KMP_DUPLICATE_LIB_OK=TRUE` (pre-existing environment quirk of the installed torch/numpy builds).

## Architecture (per task: `math/`, `boolean/`)

- `model.py` — the model classes only (`Head` → `MultiHeadAttention` → `Block` → `GPTLanguageModel`, causal self-attention via a `tril` mask buffer). Zero side effects; all hyperparameters flow in via constructor args: `GPTLanguageModel(vocab_size, config, dropout=0.2)` where `config` is one of the `util/model_config.py` dicts. **The two tasks' copies deliberately use different attribute names** (math: `self_attention/feedforward/layer_norm_1/layer_norm_2/layer_norm/dense_layer`; boolean: `sa/ffwd/ln1/ln2/ln_f/lm_head`) — these must NOT be renamed/unified, since the saved checkpoints' state_dict keys depend on them.
- `data.py` — corpus loading, tokenizing, vocab building, train/val splits, and `get_batch`, all as functions (nothing runs at import). Math has the 3-stage curriculum (`build_vocab_and_splits`, `select_stage` — the 33%/66% stage switch takes `max_iters` as a parameter); boolean has a hardcoded `VOCABULARY` constant and a single 90/10 split.
- `checkpoint.py` — `load_checkpoint()` returns `(model, vocabulary, encode, decode, device)` ready for inference: loads the **saved** vocab (never re-derives it), builds the model, `load_state_dict(strict=True)`, `.eval()`. `save_checkpoint()` writes weights + vocab together plus a JSON metadata sidecar. Device selection (`mps` if available, else `cpu`) lives here.
- `train.py` — training loop. Hyperparameters are constants at the top; `main()` takes them all as keyword args so smoke tests can run `main(config=small_model, max_iters=30, ..., save_weights=False, plot_path=None)` without editing the file. **Saving is opt-in** (`SAVE_WEIGHTS = False`) and targets `*_new.pth`/`*_new.pt` filenames, never the committed checkpoints. Boolean's `weighted_cross_entropy_loss` (up-weights the True/False answer token after `=`; results.txt shows 20× beat the shipped 5×) is a module-level function taking the token ids explicitly.
- `evaluation.py` — importable `evaluate(...)` + `main()` under a `__main__` guard with `torch.manual_seed(1337)`, so runs are reproducible. Loads via `checkpoint.load_checkpoint()`; reports accuracy per operator (math) / per depth (boolean) plus total. `use_baseline=True` swaps the model for a random baseline.
- `prompt.py` — interactive REPL: type an expression, model generates the completion. Exits on Ctrl-C or EOF.
- `util/tokenizer.py` — math: two strategies via `get_tokenizer(type=...)` — `'char'` (`CharacterTokenizer`) and `'number-position'` (default; `NumberPositionTokenizer`, digits with positional unit markers `U`/`T`/`H`, e.g. `123` → `H1 T2 U3`, optionally zero-padded). Inline `unittest` tests: `python -m unittest final.math.util.tokenizer`. Boolean: a single `whitespace_tokenizer` function. Tokenizer choice materially affects accuracy (see `results.txt` — `number-position` with padding substantially outperforms `char`).
- `util/generate_dataset.py` — synthesizes expression datasets; `util/model_config.py` — the four size presets (`small`/`medium`/`large`/`xl`).
- `decoder_encoder.py` (repo root) — trivial shared token↔integer vocab encode/decode, used by both tasks.
- `datasets/` (math) / `data/` (boolean) — pre-generated text files, one expression per line as `lhs=rhs`; `math/datasets/curriculum/` holds the three curriculum stages plus the mixed test set.
- `results.txt` per task — accuracy numbers by model size/tokenizer combo; source of truth for "which config performed best". The dated post-refactor rows at the bottom are seeded (`manual_seed(1337)`) regression baselines against the committed weights.
- `plots/` — training-loss curves written by `train.py`.

## Key gotchas

- The committed checkpoints (`math/model_weights_part1.pth` + `math_vocab.pt`, `boolean/model_weights_part2.pth` + `boolean_vocab.pt`) were both trained with their task's `xl_model` preset. Weights and vocab are a matched pair — swapping tokenizer or dataset without regenerating both together breaks decode/eval. Inference/eval always load the saved `*_vocab.pt`, never a re-derived vocab.
- Training never overwrites committed checkpoints: `train.py` saves only when `save_weights=True` and writes to `*_new.*` paths. Rename deliberately after verifying a run.
- Evaluation uses multinomial sampling; the `__main__` guards seed with 1337 for reproducibility. Note: the boolean results.txt xl rows (0.983/0.987) do not reproduce against the current committed checkpoint — both the old and refactored eval scripts give 0.9236 on it; the seeded post-refactor rows are the current baseline.
- `device` is auto-selected as `mps` (Apple Silicon) if available, else `cpu`. There's no CUDA branch.
