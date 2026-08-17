import torch
from matplotlib import pyplot as plt

from final.math.checkpoint import BASE_DIR, save_checkpoint, default_device
from final.math.data import build_vocab_and_splits, select_stage, get_batch
from final.math.model import GPTLanguageModel
from final.math.util.model_config import xl_model

# hyperparameters
CONFIG = xl_model
MAX_ITERS = 9000
EVAL_INTERVAL = 500
LEARNING_RATE = 3e-4
EVAL_ITERS = 200
DROPOUT = 0.2
SEED = 1337
# saving is opt-in and never targets the committed checkpoint
SAVE_WEIGHTS = False
OUT_WEIGHTS = BASE_DIR / 'model_weights_part1_new.pth'
OUT_VOCAB = BASE_DIR / 'math_vocab_new.pt'
# ------------


def main(config=CONFIG, max_iters=MAX_ITERS, eval_interval=EVAL_INTERVAL, eval_iters=EVAL_ITERS,
         learning_rate=LEARNING_RATE, dropout=DROPOUT, save_weights=SAVE_WEIGHTS, show_plot=True,
         plot_path=BASE_DIR / 'plots' / 'math_gpt_xl.png'):
    torch.manual_seed(SEED)
    device = default_device()

    batch_size = config['batch_size']
    block_size = config['block_size']

    vocabulary, encode, decode, splits = build_vocab_and_splits()

    model = GPTLanguageModel(len(vocabulary), config, dropout=dropout)
    model = model.to(device)
    print(sum(p.numel() for p in model.parameters()) / 1e6, 'M parameters')

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-1)

    @torch.no_grad()
    def estimate_loss(epoch):
        losses_by_split = {}
        model.eval()
        train_data, val_data = select_stage(epoch, max_iters, splits)
        for split in ['train', 'val']:
            losses = torch.zeros(eval_iters)
            for iteration in range(eval_iters):
                X, Y = get_batch(split, train_data, val_data, batch_size, block_size, device)
                _, loss = model(X, Y)
                losses[iteration] = loss.item()
            losses_by_split[split] = losses.mean()
        model.train()
        return losses_by_split

    training_losses = []
    for iteration in range(max_iters):
        try:
            if iteration % eval_interval == 0 or iteration == max_iters - 1:
                losses = estimate_loss(epoch=iteration)
                print(f"step {iteration}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

            train_data, val_data = select_stage(iteration, max_iters, splits)
            x_batch, y_batch = get_batch('train', train_data, val_data, batch_size, block_size, device)

            logits, loss = model(x_batch, y_batch)
            training_losses.append(loss.item())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        except KeyboardInterrupt:
            print('Training was stopped')
            break

    if save_weights:
        print(f'saving model weights to {OUT_WEIGHTS}')
        save_checkpoint(model, vocabulary, OUT_WEIGHTS, OUT_VOCAB, metadata={
            'config': config,
            'tokenizer': 'number-position',
            'padding': True,
            'vocab_size': len(vocabulary),
            'max_iters': max_iters,
            'learning_rate': learning_rate,
            'dropout': dropout,
            'seed': SEED,
        })

    if plot_path or show_plot:
        plt.figure(figsize=(6, 4))
        plt.plot(range(len(training_losses)), training_losses, label="Training CE loss")
        plt.xlabel("Step")
        plt.ylabel("Cross-entropy loss")
        plt.title("Training loss MathGPT")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        if plot_path:
            plt.savefig(plot_path, dpi=200)
        if show_plot:
            plt.show()


if __name__ == '__main__':
    main()
