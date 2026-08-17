from pathlib import Path

import torch

from final.boolean.util.tokenizer import whitespace_tokenizer
from final.decoder_encoder import create_encoder_decoder

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DATA_PATH = BASE_DIR / 'data' / 'split_datasets' / 'train_mix_depth_all_unsymmetric.txt'

# fixed vocab; must stay in sync with whitespace_tokenizer output (whitespace kept as tokens)
VOCABULARY = ['\n', '=', 'True', 'False', 'AND', 'OR', 'XOR', 'NOT', '(', ')', ' ']


def load_train_text(path=TRAIN_DATA_PATH):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


def build_splits():
    """Tokenize the training corpus and return (vocabulary, encode, decode, train_data, val_data)."""
    text = load_train_text()
    encode, decode = create_encoder_decoder(vocabulary=VOCABULARY)

    data = torch.tensor(encode(whitespace_tokenizer(text)), dtype=torch.long)
    split_index = int(0.9 * len(data))
    return VOCABULARY, encode, decode, data[:split_index], data[split_index:]


def get_batch(split, train_data, val_data, batch_size, block_size, device):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i: i + block_size] for i in ix])
    y = torch.stack([data[i + 1: i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y
