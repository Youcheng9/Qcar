"""Plot early-fusion training results saved by train.py.

Usage:
    python plot_results.py training_results.json
"""

import argparse
import json
import os

import matplotlib.pyplot as plt


def plot_results(results_path, output_dir):
    with open(results_path, 'r', encoding='utf-8') as f:
        results = json.load(f)

    history = results['history']
    epochs = range(1, len(history['loss']) + 1)
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, history['loss'], label='train loss')
    if 'val_loss' in history:
        ax.plot(epochs, history['val_loss'], label='validation loss')
    ax.set_title('Total training and validation loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Huber loss')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'loss.png'), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, name in zip(axes, ('steering', 'throttle')):
        key = name + '_loss'
        val_key = 'val_' + key
        axis.plot(epochs, history[key], label='train')
        if val_key in history:
            axis.plot(epochs, history[val_key], label='validation')
        axis.set_title(name.capitalize() + ' loss')
        axis.set_xlabel('Epoch')
        axis.set_ylabel('Huber loss')
        axis.grid(True, alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'output_losses.png'), dpi=150)
    plt.close(fig)

    test = results.get('test_results', {})
    names = ['loss', 'steering_loss', 'throttle_loss']
    values = [test[name] for name in names if name in test]
    labels = [name.replace('_', '\\n') for name in names if name in test]
    if values:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(labels, values)
        ax.set_title('Final test metrics')
        ax.set_ylabel('Loss')
        ax.grid(axis='y', alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, 'test_metrics.png'), dpi=150)
        plt.close(fig)

    print('Saved plots to', os.path.abspath(output_dir))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', help='JSON file written by train.py')
    parser.add_argument('--output-dir', default=None,
                        help='Directory for PNG files (default: next to JSON)')
    args = parser.parse_args()
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.results)), 'plots')
    plot_results(args.results, output_dir)


if __name__ == '__main__':
    main()
