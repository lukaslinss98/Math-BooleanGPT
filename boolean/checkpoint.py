import json
from pathlib import Path

import torch

from final.boolean.model import GPTLanguageModel
from final.boolean.util.model_config import xl_model
from final.decoder_encoder import create_encoder_decoder

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / 'model_weights_part2.pth'
VOCAB_PATH = BASE_DIR / 'boolean_vocab.pt'


def default_device():
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def load_checkpoint(weights_path=WEIGHTS_PATH, vocab_path=VOCAB_PATH, config=xl_model, device=None):
    """Load saved vocab + weights into a ready-to-use eval-mode model."""
    device = device or default_device()
    vocabulary = torch.load(vocab_path)
    model = GPTLanguageModel(len(vocabulary), config)
    model.load_state_dict(torch.load(weights_path, map_location=device), strict=True)
    model.to(device)
    model.eval()
    encode, decode = create_encoder_decoder(vocabulary=vocabulary)
    return model, vocabulary, encode, decode, device


def save_checkpoint(model, vocabulary, weights_path, vocab_path, metadata=None):
    """Save weights and the vocab they were trained with together, plus a metadata sidecar."""
    torch.save(model.state_dict(), weights_path)
    torch.save(vocabulary, vocab_path)
    if metadata is not None:
        sidecar = Path(weights_path).with_suffix('.json')
        with open(sidecar, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)
