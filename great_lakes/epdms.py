"""EPDMS from the per-scene NAVSIM v2 sub-scores."""
import csv

MULTIPLIERS = (
    'no_at_fault_collisions',
    'drivable_area_compliance',
    'driving_direction_compliance',
    'traffic_light_compliance',
)
WEIGHTS = {
    'ego_progress': 5,
    'time_to_collision_within_bound': 5,
    'lane_keeping': 2,
    'history_comfort': 2,
}
SUBSCORES = MULTIPLIERS + tuple(WEIGHTS)


def epdms(row):
    """Score one scene on the 0-100 scale.

    The devkit's human-penalty filter updates the sub-scores but not its own
    pdm_score column, so the score has to be recomputed (the official
    run_pdm_score_one_stage.py does the same). Two-frame extended comfort is
    left out because our scenes have no scored previous frame.
    """
    score = 100.0
    for name in MULTIPLIERS:
        score *= float(row[name])
    weighted = sum(w * float(row[name]) for name, w in WEIGHTS.items())
    return score * weighted / sum(WEIGHTS.values())


def summarize(rows):
    valid = [row for row in rows if row['valid']]
    names = ('epdms', 'unfiltered_score') + SUBSCORES
    return {
        'benchmark': 'NAVSIM v2 navtest, one stage',
        'scored': len(valid),
        'failed': len(rows) - len(valid),
        **{name: sum(row[name] for row in valid) / len(valid) for name in names if valid},
    }


def write_csv(path, rows):
    fields = ['token', 'valid', 'epdms', 'unfiltered_score', *SUBSCORES]
    if any('error' in row for row in rows):
        fields.append('error')
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)
