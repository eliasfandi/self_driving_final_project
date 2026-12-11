"""Collect the run summaries into one comparison table."""
import argparse
import csv
import json
from pathlib import Path

MODELS = ('recogdrive', 'drivevla', 'autovla')
# INT8 counts as "retained" if it stays within these drops of its own baseline.
# We picked them before running anything.
EPDMS_DROP_MAX = 2.0
MULTIPLIER_DROP_MAX = 0.02
MULTIPLIERS = ('no_at_fault_collisions', 'drivable_area_compliance',
               'driving_direction_compliance', 'traffic_light_compliance')


def load_run(path):
    run = json.loads((path / 'summary.json').read_text())
    return {
        'latency_median_s': run['latency_median_s'],
        'latency_p95_s': run['latency_p95_s'],
        'peak_allocated_gb': run['peak_allocated_bytes_mean'] / 1e9,
        'peak_reserved_gb': run['peak_reserved_bytes_max'] / 1e9,
        'vlm_weights_gb': run['weights']['vlm_bytes'] / 1e9,
        **json.loads((path / 'epdms_summary.json').read_text()),
    }


def retained(base, quantized):
    if base['epdms'] - quantized['epdms'] > EPDMS_DROP_MAX:
        return False
    return all(base[m] - quantized[m] <= MULTIPLIER_DROP_MAX + 1e-9 for m in MULTIPLIERS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path)
    p.add_argument('--limit', type=int, help='read the runs made with this --limit')
    args = p.parse_args()
    suffix = f'-n{args.limit}' if args.limit else ''

    rows = []
    for model in MODELS:
        base = load_run(args.results / f'{model}-fp16{suffix}')
        quantized = load_run(args.results / f'{model}-int8{suffix}')
        rows.append({'model': model, 'precision': 'fp16', **base})
        rows.append({'model': model, 'precision': 'int8', **quantized,
                     'retained': retained(base, quantized)})
    path = args.results / f'comparison{suffix}.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, rows[1].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['model']:>10} {row['precision']}  EPDMS {row['epdms']:5.2f}  "
              f"{1000 * row['latency_median_s']:5.0f} ms  {row['peak_allocated_gb']:5.2f} GB  "
              f"{row.get('retained', '')}")


if __name__ == '__main__':
    main()
