"""Latency and GPU memory measurement shared by the three model runners."""
import csv
import json
import time
import traceback

import numpy as np
import torch

WARMUP_CYCLES = 5


def write_csv(path, rows):
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def check_poses(poses):
    poses = np.asarray(poses)
    if poses.ndim != 2 or poses.shape[1] != 3 or not np.isfinite(poses).all():
        raise ValueError(f'Invalid trajectory with shape {poses.shape}')
    return poses


def timed(compute, inputs):
    """Run one planning cycle. Returns (output, latency and peak memory)."""
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = compute(inputs)
    torch.cuda.synchronize()
    return output, {
        'latency_s': time.perf_counter() - start,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
    }


def run_scenes(tokens, load, compute, output):
    """Plan every scene, timing compute() but not load().

    The first scene is repeated WARMUP_CYCLES times before anything is recorded.
    """
    inputs = load(tokens[0])
    warmup = [timed(compute, inputs)[1]['latency_s'] for _ in range(WARMUP_CYCLES)]
    rows = []
    for token in tokens:
        row = {'token': token, 'valid': False}
        try:
            poses, stats = timed(compute, load(token))
            row.update(stats)
            (output / f'{token}.json').write_text(json.dumps(check_poses(poses).tolist()))
            row['valid'] = True
        except Exception:
            row['error'] = traceback.format_exc()
        rows.append(row)
        write_csv(output / 'scores.csv', rows)
    return rows, warmup


def write_summary(output, rows, warmup, weights, model, precision, seed, revision):
    """Write summary.json, then exit with an error if any scene failed."""
    valid = [row for row in rows if row['valid']]
    summary = {
        'model': model,
        'precision': precision,
        'upstream_revision': revision,
        'seed': seed,
        'gpu': torch.cuda.get_device_name(0),
        'torch': torch.__version__,
        'requested': len(rows),
        'failed': len(rows) - len(valid),
        'warmup_latency_s': warmup,
        'weights': weights,
    }
    if valid:
        latency = [row['latency_s'] for row in valid]
        allocated = [row['peak_allocated_bytes'] for row in valid]
        summary.update({
            'latency_median_s': float(np.percentile(latency, 50)),
            'latency_p95_s': float(np.percentile(latency, 95)),
            'peak_allocated_bytes_mean': float(np.mean(allocated)),
            'peak_reserved_bytes_max': max(row['peak_reserved_bytes'] for row in valid),
        })
    text = json.dumps(summary, indent=2)
    (output / 'summary.json').write_text(text + '\n')
    print(text)
    if summary['failed']:
        raise SystemExit(f"{summary['failed']} scenes failed, see scores.csv")
