import torch

from final.decoder_encoder import create_encoder_decoder
from final.math.math_gpt import GPTLanguageModel
from final.math.util.tokenizer import get_tokenizer

if __name__ == '__main__':

    device = 'mps' if torch.backends.mps.is_available() else 'cpu'

    model = GPTLanguageModel()
    state_dictionary = torch.load('model_weights_part1.pth', map_location=device)
    model.load_state_dict(state_dict=state_dictionary)
    model.to(device)
    model.eval()
    tokenizer = get_tokenizer(type='number-position')

    encode, decode = create_encoder_decoder(vocabulary=(torch.load('math_vocab.pt')))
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
        except KeyboardInterrupt:
            running = False
