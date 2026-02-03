import random
import re

import numpy as np
import torch

from final.decoder_encoder import create_encoder_decoder
from final.math.util.tokenizer import NumberPositionTokenizer, get_tokenizer
from math_gpt import GPTLanguageModel

device = 'mps' if torch.backends.mps.is_available() else 'cpu'

model = GPTLanguageModel()
state_dictionary = torch.load('model_weights_part1.pth', map_location=device)
model.load_state_dict(state_dict=state_dictionary)
model.to(device)
model.eval()
tokenizer = get_tokenizer(type='number-position')
use_baseline =  False

with open('/Users/lukas/dev/machine_learning/final/math/datasets/curriculum/test_curriculum_mixed.txt', 'r',
          encoding='utf-8') as f:
    text = f.read()

vocab = torch.load('math_vocab.pt')
encode, decode = create_encoder_decoder(vocabulary=vocab)


def get_operation(expression: str) -> str:
    match = re.search(r'[+\-*/]', expression)
    return match.group()


number_sucess = 0
success_by_operation = {}

number_by_operation = {}


for line in text.split('\n')[:-1]:
    expression, expected = line.split('=')
    operation = get_operation(expression)
    number_by_operation[operation] = number_by_operation.get(operation, 0) + 1

    result = None
    if use_baseline:
        result = random.choice(np.linspace(-999, 999, 1999))

    else:

        tokenized = tokenizer.tokenize(expression + '=', padding=True)

        prompt = torch.tensor([encode(tokenized)], dtype=torch.long, device=device)
        output = decode(model.generate(prompt, max_new_tokens=6)[0].tolist())
        output = tokenizer.token_to_string(output)

        result = []
        operants = ['+', '-']
        for c in output:
            if c.isdigit() or c in operants:
                result.append(c)
            else:
                break

        result = ''.join(result)

    isSucess = False
    try:
        isSucess = int(expected) == int(result)
    except:
        print(f'could not parse {expected=} or {result=}')

    if isSucess:
        number_sucess += 1
        success_by_operation[operation] = success_by_operation.get(operation, 0) + 1

    print(f'Prompt:{expression}, {expected=}, {result=} | {isSucess=}\n')

for op, nu in number_by_operation.items():
    print(
        f'operation= {op}, success: {success_by_operation.get(op, 0)}, total: {nu}, success rate: {success_by_operation.get(op, 0) / nu}')

total = len(text.split('\n')[:-1])
print(f"Total Success Rate: {number_sucess / total}")
