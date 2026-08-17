import random
from pathlib import Path

import torch

from final.boolean.checkpoint import load_checkpoint
from final.boolean.util.tokenizer import whitespace_tokenizer

BASE_DIR = Path(__file__).resolve().parent
TEST_DATA_PATH = BASE_DIR / 'data' / 'split_datasets' / 'test_mix_depth_all_unsymmetric.txt'


def load_test_expressions(path=TEST_DATA_PATH):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    return text.split('\n')[:-1]


def get_depth(expression: str) -> int:
    stack = []
    max_depth = 0
    for c in expression:
        if c == '(':
            stack.append(c)
            max_depth = max(max_depth, len(stack))
        elif c == ')':
            stack.pop()

    return max_depth + 1


def predict(model, encode, decode, expression, device):
    tokenized_expression = whitespace_tokenizer(expression)
    tokenized_expression.append(' ')
    tokenized_expression.append('=')

    prompt = torch.tensor([encode(tokenized_expression)], dtype=torch.long, device=device)
    return decode(model.generate(prompt, max_new_tokens=2)[0].tolist())


def evaluate(model, encode, decode, expressions, device, use_baseline=False, verbose=True):
    number_sucess = 0
    success_by_depth = {}
    number_by_depth = {}

    for line in expressions:
        expression, expected_answer = line.split('=')
        expression = expression.strip()
        depth = get_depth(expression)
        number_by_depth[depth] = number_by_depth.get(depth, 0) + 1

        if use_baseline:
            output = random.choice(['True', 'False'])
        else:
            output = predict(model, encode, decode, expression, device)

        isSucess = expected_answer.strip() == output.strip()

        if isSucess:
            number_sucess += 1
            success_by_depth[depth] = success_by_depth.get(depth, 0) + 1

        if verbose:
            print(f'{expression=}, expected: {expected_answer.strip()}, actual: {output.strip()} | {isSucess}')

    return {
        'total': number_sucess / len(expressions),
        'success_by_depth': success_by_depth,
        'number_by_depth': number_by_depth,
    }


def main(use_baseline=False):
    model, _, encode, decode, device = load_checkpoint()
    expressions = load_test_expressions()
    results = evaluate(model, encode, decode, expressions, device, use_baseline=use_baseline)

    print('|-----------------------------result--------------------------------|')
    for depth, nu in results['number_by_depth'].items():
        success = results['success_by_depth'].get(depth, 0)
        print(f'{depth=} success: {success}, total: {nu}, success rate: {success / nu}')
    print(f"Success Rate: {results['total']}")


if __name__ == '__main__':
    torch.manual_seed(1337)
    main()
