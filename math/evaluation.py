import random
import re
from pathlib import Path

import numpy as np
import torch

from final.math.checkpoint import load_checkpoint
from final.math.util.tokenizer import get_tokenizer

BASE_DIR = Path(__file__).resolve().parent
TEST_DATA_PATH = BASE_DIR / 'datasets' / 'curriculum' / 'test_curriculum_mixed.txt'


def load_test_expressions(path=TEST_DATA_PATH):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    return text.split('\n')[:-1]


def get_operation(expression: str) -> str:
    match = re.search(r'[+\-*/]', expression)
    return match.group()


def predict(model, tokenizer, encode, decode, expression, device):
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

    return ''.join(result)


def evaluate(model, encode, decode, expressions, device, use_baseline=False, verbose=True):
    tokenizer = get_tokenizer(type='number-position')

    number_sucess = 0
    success_by_operation = {}
    number_by_operation = {}

    for line in expressions:
        expression, expected = line.split('=')
        operation = get_operation(expression)
        number_by_operation[operation] = number_by_operation.get(operation, 0) + 1

        if use_baseline:
            result = random.choice(np.linspace(-999, 999, 1999))
        else:
            result = predict(model, tokenizer, encode, decode, expression, device)

        isSucess = False
        try:
            isSucess = int(expected) == int(result)
        except:
            print(f'could not parse {expected=} or {result=}')

        if isSucess:
            number_sucess += 1
            success_by_operation[operation] = success_by_operation.get(operation, 0) + 1

        if verbose:
            print(f'Prompt:{expression}, {expected=}, {result=} | {isSucess=}\n')

    return {
        'total': number_sucess / len(expressions),
        'success_by_operation': success_by_operation,
        'number_by_operation': number_by_operation,
    }


def main(use_baseline=False):
    model, _, encode, decode, device = load_checkpoint()
    expressions = load_test_expressions()
    results = evaluate(model, encode, decode, expressions, device, use_baseline=use_baseline)

    for op, nu in results['number_by_operation'].items():
        success = results['success_by_operation'].get(op, 0)
        print(f'operation= {op}, success: {success}, total: {nu}, success rate: {success / nu}')
    print(f"Total Success Rate: {results['total']}")


if __name__ == '__main__':
    torch.manual_seed(1337)
    main()
