"""Paired INT8 vs BF16 statistics used in the report."""
import numpy as np
from scipy.stats import wilcoxon

from data import FAST, MODELS, SUBSCORES, Run, displacement


def interval(diff, n=20000):
    """95% bootstrap interval of the mean over scenes."""
    rng = np.random.default_rng(0)
    means = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def compare(label, a, b, mask=slice(None)):
    before, after = a.epdms[mask], b.epdms[mask]
    diff = after - before
    low, high = interval(diff)
    p = wilcoxon(diff).pvalue if np.count_nonzero(diff) else 1.0
    print(f'{label:34s} n={len(diff):3d}  {before.mean():5.1f} -> {after.mean():5.1f}'
          f'  diff {diff.mean():+6.2f} [{low:+.1f}, {high:+.1f}]  p={p:.2g}'
          f'  new zeros {np.sum((before > 0) & (after == 0))}'
          f'  recovered {np.sum((before == 0) & (after > 0))}')


runs = {}
for model in MODELS:
    for kind in ['fp16', 'int8']:
        runs[model, kind] = Run(f'{model}-{kind}')
    runs[model, 'eager'] = Run(f'ablation/{model}-int8-eager')

print('EPDMS, BF16 to INT8')
for model, label in MODELS.items():
    compare(label, runs[model, 'fp16'], runs[model, 'int8'])

print('\nSub-scores: NC DAC DDC TLC EP TTC LK HC')
for model, label in MODELS.items():
    for kind in ['fp16', 'int8']:
        sub = runs[model, kind].sub
        print(f'{label:12s} {kind}', ' '.join(f'{sub[k].mean():.3f}' for k in SUBSCORES))

print('\nINT8 with plain TorchAO and with our kernel')
for model, label in MODELS.items():
    eager, ours = runs[model, 'eager'], runs[model, 'int8']
    same = np.sum(np.abs(eager.poses - ours.poses).max(axis=(1, 2)) < 1e-6)
    print(f'{label:12s} median latency {np.median(eager.latency):6.2f} s -> '
          f'{np.median(ours.latency):5.2f} s, identical trajectories {same}/100')
    compare('  BF16 to plain TorchAO', runs[model, 'fp16'], eager)
    compare('  plain TorchAO to our kernel', eager, ours)

print('\nAutoVLA INT8, split by cycle time')
bf16, int8 = runs['autovla', 'fp16'], runs['autovla', 'int8']
moved = displacement(bf16, int8)
fast = int8.latency < FAST
loss = int8.epdms - bf16.epdms
for label, mask in [('fast', fast), ('slow', ~fast)]:
    compare(label, bf16, int8, mask)
    corr = np.corrcoef(bf16.path_length()[mask], int8.path_length()[mask])[0, 1]
    print(f'   median latency {np.median(int8.latency[mask]):.2f} s (BF16 '
          f'{np.median(bf16.latency[mask]):.2f} s), median displacement '
          f'{np.median(moved[mask]):.2f} m, path length correlation {corr:.3f}, '
          f'share of the loss {loss[mask].sum() / loss.sum():.0%}')
    print(f'   path length BF16 {bf16.path_length()[mask].mean():.1f} +- '
          f'{bf16.path_length()[mask].std():.1f} m, INT8 {int8.path_length()[mask].mean():.1f} +- '
          f'{int8.path_length()[mask].std():.1f} m')
same = moved < 1e-6
print(f'scenes with identical output: {same.sum()}, median latency BF16 '
      f'{np.median(bf16.latency[same]):.2f} s, INT8 {np.median(int8.latency[same]):.2f} s')
for model, label in MODELS.items():
    d = displacement(runs[model, 'fp16'], runs[model, 'int8'])
    print(f'{label:12s} displacement BF16 to INT8: median {np.median(d):.2f} m, '
          f'90th percentile {np.percentile(d, 90):.2f} m, identical {np.sum(d < 1e-6)}')
d = displacement(runs['drivevla', 'eager'], runs['drivevla', 'int8'])
print(f'DriveVLA-W0 between the two INT8 runs: median {np.median(d):.2f} m')
