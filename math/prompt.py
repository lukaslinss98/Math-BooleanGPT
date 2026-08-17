import torch

from final.math.checkpoint import load_checkpoint
from final.math.util.tokenizer import get_tokenizer

if __name__ == '__main__':

    model, _, encode, decode, device = load_checkpoint()
    tokenizer = get_tokenizer(type='number-position')
    running = True

    while running:
        try:
            print('What should I solve?')
            prompt = input()
            prompt = prompt + '=' if prompt[-1] != '=' else prompt
            tokenized = tokenizer.tokenize(prompt, padding=True)

            prompt = torch.tensor([encode(tokenized)], dtype=torch.long, device=device)
            output = decode(model.generate(prompt, max_new_tokens=3)[0].tolist())
            output = tokenizer.token_to_string(output)

            result = []
            operants = ['+', '-']
            for c in output:
                if c.isdigit() or c in operants:
                    result.append(c)
                else:
                    break

            result = ''.join(result)
            print(result)
        except (KeyboardInterrupt, EOFError):
            running = False
