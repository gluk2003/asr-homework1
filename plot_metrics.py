"""Строит графики только из реально записанных метрик эпох."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from asr_hw import read_jsonl


def plot(path, output):
    rows = read_jsonl(path)
    if not rows:
        raise ValueError('Нет измеренных метрик; графики нельзя создать')
    plt.rcParams.update({'font.size': 11})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
    for ax, keys, title in zip(axes, [('train_loss','val_loss'),('val_wer','val_cer'),('val_sentence_accuracy',)],
                              ['CTC loss', 'Validation errors', 'Exact sentence accuracy']):
        for key in keys:
            values = [(r['epoch'], r[key]) for r in rows if key in r]
            if values:
                ax.plot(*zip(*values), marker='o', label=key)
        ax.set(title=title, xlabel='Epoch'); ax.grid(alpha=.25); ax.legend()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180); plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('metrics'); p.add_argument('--out', required=True)
    a=p.parse_args(); plot(a.metrics,a.out)
