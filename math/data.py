from pathlib import Path

import torch

from final.decoder_encoder import create_encoder_decoder
from final.math.util.tokenizer import get_tokenizer

BASE_DIR = Path(__file__).resolve().parent
CURRICULUM_DIR = BASE_DIR / 'datasets' / 'curriculum'


def load_curriculum_texts():
    parts = []
    for part in (1, 2, 3):
        path = CURRICULUM_DIR / f'training_curriculum_part{part}.txt'
        with open(path, 'r', encoding='utf-8') as f:
            parts.append(f.read())
    return parts


def build_vocab_and_splits():
    """Tokenize the full curriculum, derive the vocab, and return per-stage train/val splits."""
    parts = load_curriculum_texts()
    tokenizer = get_tokenizer(type='number-position')

    tokenized_curriculum = tokenizer.tokenize('\n'.join(parts), padding=True)
    vocabulary = sorted(list(set(tokenized_curriculum)))
    encode, decode = create_encoder_decoder(vocabulary=vocabulary)

    splits = []
    for part in parts:
        data = torch.tensor(encode(tokenizer.tokenize(part, padding=True)), dtype=torch.long)
        split_index = int(0.9 * len(data))
        splits.append((data[:split_index], data[split_index:]))

    return vocabulary, encode, decode, splits


def select_stage(iteration, max_iters, splits):
    """Curriculum schedule: stage 1 -> 2 -> 3 at 33% / 66% of training."""
    if iteration < max_iters * 0.33:
        return splits[0]
    elif iteration < max_iters * 0.66:
        return splits[1]
    else:
        return splits[2]


def get_batch(split, train_data, val_data, batch_size, block_size, device):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y
