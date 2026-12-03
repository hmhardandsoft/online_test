"""Independently integrate saved publications and audit rendered progress."""
import argparse
from bisect import bisect_right
import csv
import json
from pathlib import Path


def verify(run):
    run = Path(run)
    segments = json.loads((run/'feedback_segments.json').read_text(encoding='utf-8'))
    predictions = json.loads((run/'predictions.json').read_text(encoding='utf-8'))
    curves = {}
    segment_errors = []
    for s in segments:
        pubs = sorted((p['publication_time'], p['prediction']) for p in predictions
                      if p['publication_time'] is not None and p['test_id'] == s['test_id']
                      and p['stimulus_id'] == s['stimulus_id'])
        start, end = s['start'], min(s['budget_end'], s['actual_end'] or s['budget_end'])
        held = 0
        points, areas, labels = [start], [0.], []
        for t, label in pubs:
            if t <= start:
                held = label
            elif t < end:
                labels.append(held)
                areas.append(areas[-1]+(t-points[-1])*(held == s['target']))
                points.append(t)
                held = label
        labels.append(held)
        areas.append(areas[-1]+(end-points[-1])*(held == s['target']))
        points.append(end)
        labels.append(held)
        curves[(s['test_id'], s['segment'])] = (s, points, areas, labels)
        if s['valid'] and abs(areas[-1]-s['correct_seconds']) > 1e-7:
            segment_errors.append(s['segment'])
    checked = invalid = 0
    mismatches = []
    previous = {}
    with (run/'frames.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if not row.get('feedback_segment_id') or int(row['feedback_segment_id']) == 0:
                continue
            if int(row['feedback_valid']) != 1:
                invalid += 1
                continue
            key = (int(row['test_id']), int(row['feedback_segment_id']))
            s, times, areas, labels = curves[key]
            t = min(float(row['feedback_asof_time']), times[-1])
            i = max(0, bisect_right(times, t)-1)
            expected = (areas[i]+max(0., t-times[i])*(labels[i] == s['target']))/s['budget_seconds']
            actual = float(row['feedback_ratio'])
            if abs(actual-expected) > 1e-7 or actual+1e-12 < previous.get(key, 0.):
                mismatches.append(int(row['frame']))
            previous[key] = actual
            checked += 1
    invalid_segments = sum(not s['valid'] for s in segments)
    complete = checked > 0 and invalid_segments == 0
    report = dict(schema_version=1, checked_frames=checked, unscored_or_invalid_frames=invalid,
                  invalid_segments=invalid_segments, verification_complete=complete,
                  frame_mismatches=mismatches, segment_mismatches=segment_errors,
                  passed=complete and not mismatches and not segment_errors,
                  basis='Independent held-label integration of predictions.json; excludes no switch interval.')
    (run/'feedback_validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    args = parser.parse_args()
    result = verify(args.run)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
