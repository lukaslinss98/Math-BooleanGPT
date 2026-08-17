import torch

from final.boolean.checkpoint import load_checkpoint
from final.boolean.util.tokenizer import whitespace_tokenizer

if __name__ == '__main__':

    model, _, encode, decode, device = load_checkpoint()
    running = True

    while running:
        try:
            print('What should I solve?')
            prompt = input()
            tokenized = whitespace_tokenizer(prompt)
            tokenized = tokenized + ['='] if tokenized[-1] != '=' else tokenized

            prompt = torch.tensor([encode(tokenized)], dtype=torch.long, device=device)
            result = decode(model.generate(prompt, max_new_tokens=3)[0].tolist())
            print(result.strip())
        except (KeyboardInterrupt, EOFError):
            running = False
