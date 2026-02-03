import torch

from final.boolean.boolean_gpt import GPTLanguageModel
from final.boolean.util.tokenizer import whitespace_tokenizer
from final.decoder_encoder import create_encoder_decoder

if __name__ == '__main__':

    device = 'mps' if torch.backends.mps.is_available() else 'cpu'

    model = GPTLanguageModel()
    state_dictionary = torch.load('model_weights_part2.pth', map_location=device)
    model.load_state_dict(state_dict=state_dictionary)
    model.to(device)
    model.eval()

    vocab = torch.load('boolean_vocab.pt')
    encode, decode = create_encoder_decoder(vocabulary=vocab)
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
        except KeyboardInterrupt:
            running = False
