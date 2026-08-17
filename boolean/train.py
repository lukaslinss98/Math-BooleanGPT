import torch
from matplotlib import pyplot as plt
from torch.nn import functional as F

from final.boolean.checkpoint import BASE_DIR, save_checkpoint, default_device
from final.boolean.data import build_splits, get_batch
from final.boolean.model import GPTLanguageModel
from final.boolean.util.model_config import xl_model

# hyperparameters
CONFIG = xl_model
MAX_ITERS = 5000
EVAL_INTERVAL = 500
LEARNING_RATE = 3e-4
EVAL_ITERS = 200
DROPOUT = 0.2
SEED = 1337
ANSWER_LOSS_WEIGHT = 5.0
# saving is opt-in and never targets the committed checkpoint
SAVE_WEIGHTS = False
OUT_WEIGHTS = BASE_DIR / 'model_weights_part2_new.pth'
OUT_VOCAB = BASE_DIR / 'boolean_vocab_new.pt'
# ------------


def weighted_cross_entropy_loss(x_batch, y_batch, logits, equals_token_id, boolean_token_ids, weight=ANSWER_LOSS_WEIGHT):
    """Cross entropy with the answer tokens (True/False right after '=') up-weighted."""
    batch_dim, context_dim = x_batch.shape

    previous_is_equals = torch.zeros_like(y_batch, dtype=torch.bool)
    previous_is_equals[:, 1:] = (x_batch[:, :-1] == equals_token_id)

    is_boolean_token = (y_batch == boolean_token_ids[0]) | (y_batch == boolean_token_ids[1])

    logits_flat = logits.view(batch_dim * context_dim, -1)
    targets_flat = y_batch.view(batch_dim * context_dim)

    weights = torch.ones_like(y_batch, dtype=torch.float32)

    answer_positions = previous_is_equals & is_boolean_token
    weights[answer_positions] = weight

    weights_flat = weights.view(batch_dim * context_dim)
    per_token_cross_entropy = F.cross_entropy(logits_flat, targets_flat, reduction='none')

    return (per_token_cross_entropy * weights_flat).sum() / weights_flat.sum()


def main(config=CONFIG, max_iters=MAX_ITERS, eval_interval=EVAL_INTERVAL, eval_iters=EVAL_ITERS,
         learning_rate=LEARNING_RATE, dropout=DROPOUT, answer_loss_weight=ANSWER_LOSS_WEIGHT,
         save_weights=SAVE_WEIGHTS, show_plot=True, plot_path=BASE_DIR / 'plots' / 'boolean_gpt_xl.png'):
    torch.manual_seed(SEED)
    device = default_device()

    batch_size = config['batch_size']
    block_size = config['block_size']

    vocabulary, encode, decode, train_data, val_data = build_splits()
    equals_token_id = encode(['='])[0]
    boolean_token_ids = (encode(['True'])[0], encode(['False'])[0])

    model = GPTLanguageModel(len(vocabulary), config, dropout=dropout)
    model = model.to(device)
    print(sum(p.numel() for p in model.parameters()) / 1e6, 'M parameters')

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-1)

    def compute_loss(x_batch, y_batch, logits):
        return weighted_cross_entropy_loss(x_batch, y_batch, logits, equals_token_id,
                                           boolean_token_ids, weight=answer_loss_weight)

    @torch.no_grad()
    def estimate_loss():
        losses_by_split = {}
        model.eval()
        for split in ['train', 'val']:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                x_batch, y_batch = get_batch(split, train_data, val_data, batch_size, block_size, device)
                logits, _ = model(x_batch, y_batch)
                losses[k] = compute_loss(x_batch, y_batch, logits).item()
            losses_by_split[split] = losses.mean()
        model.train()
        return losses_by_split

    training_losses = []
    for iteration in range(max_iters):
        try:
            if iteration % eval_interval == 0 or iteration == max_iters - 1:
                losses = estimate_loss()
                print(f"step {iteration}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

            x_batch, y_batch = get_batch('train', train_data, val_data, batch_size, block_size, device)

            logits, _ = model(x_batch, y_batch)
            optimizer.zero_grad(set_to_none=True)

            loss = compute_loss(x_batch, y_batch, logits)
            training_losses.append(loss.item())
            loss.backward()
            optimizer.step()
        except KeyboardInterrupt:
            print('Training was stopped')
            break

    if save_weights:
        print(f'saving model weights to {OUT_WEIGHTS}')
        save_checkpoint(model, vocabulary, OUT_WEIGHTS, OUT_VOCAB, metadata={
            'config': config,
            'tokenizer': 'whitespace',
            'vocab_size': len(vocabulary),
            'max_iters': max_iters,
            'learning_rate': learning_rate,
            'dropout': dropout,
            'answer_loss_weight': answer_loss_weight,
            'seed': SEED,
        })

    if plot_path or show_plot:
        plt.figure(figsize=(6, 4))
        plt.plot(range(len(training_losses)), training_losses, label="Training CE loss")
        plt.xlabel("Step")
        plt.ylabel("Weighted Cross-entropy loss")
        plt.title("Training loss BooleanGPT")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        if plot_path:
            plt.savefig(plot_path, dpi=200)
        if show_plot:
            plt.show()


if __name__ == '__main__':
    main()
