"""Optional local reconstruction of the six AC25 heads. Explicit opt-in, no weights saved."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import visible, need
from dataset import SEEDS, read, paired_rows
import head


def training_views(tasks, rows, masks, seed):
    need(len(tasks) == len(rows) == 16, 'only AC25 train')
    paired, single = [], []
    for i, (t,r) in enumerate(zip(tasks, rows, strict=True)):
        need(t['split'] == 'train' and r['i'] == i and r['fold'] == 0, 'training rows only')
        s = masks[str(seed)][i]
        paired.append(dict(visible(t), x=r['x'], y=r['y']))
        single.append(dict(visible(t), s=s, r=r['x'] if s else r['y']))
    return {'paired': paired, 'outcome': single}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--refit', action='store_true', required=True,
                     help='explicitly fit using the historical AC25 training panel')
    cli.parse_args()
    d, c, tri = read(25)
    rows = paired_rows(d, tri, train=True)
    z = [x['legacy']['z'] for x in c[:16]]
    models = {}
    for seed in SEEDS:
        views = training_views(d['tasks'][:16], rows, d['masks'], seed)
        for mode, data in views.items():
            models[f'{mode}_{seed}'] = head.fit(data, mode, seed, offsets=z)
    # Only now compare with the stored predictions on other states, without selecting a seed.
    for v in (25,26,27):
        d, c, _ = read(v)
        start = 16 if v == 25 else 0
        for name, model in models.items():
            y = [head.predict(model, t['A'], t['B'], offset=c[t['i']]['legacy']['z'])
                 for t in d['tasks'][start:]]
            ref = d['predictions'][name]
            err = max(abs(a-b) for a,b in zip(y, ref, strict=True))
            print(f'AC{v} {name:<16} max probability error {err:.3g}')
            need(err < 2e-10, 'historical prediction mismatch')


if __name__ == '__main__':
    main()
