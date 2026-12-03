"""Shared, observation-only host pipeline timing report for both paradigms.

No model loads, EEG processing, runtime thresholds or changes to feedback.
Run: python pipeline_diagnostics.py RUN
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import csv
import json
from pathlib import Path

import numpy as np


SCHEMA_VERSION = 1


def number(row, key):
    value = row.get(key)
    return None if value is None or value == "" else float(value)


def stats(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(count=0, p50=None, p95=None, p99=None, maximum=None)
    return dict(count=len(values), p50=float(np.percentile(values, 50)),
                p95=float(np.percentile(values, 95)), p99=float(np.percentile(values, 99)),
                maximum=float(values.max()))


def difference(row, end, begin):
    a, b = number(row, end), number(row, begin)
    return None if a is None or b is None else a-b


def summarize(summary, batches, decoder_batches, predictions, frames):
    """All durations in seconds. Missing legacy fields remain unavailable."""
    cfg = summary['config']
    fs = cfg['fs']
    stage_names = summary.get('stage_codes', {})
    def stage_name(row):
        value = row.get('stage')
        if value is None or value == '':
            return 'unknown_legacy'
        return stage_names.get(str(int(value)), str(value))

    report = dict(schema_version=SCHEMA_VERSION, units='seconds',
        mode='offline_observation_only',
        interpretation='Host timestamps and sample-index backlog; not ADC/light onset or physical end-to-end latency.',
        definitions={
            'batch_interval_seconds': 'Adjacent get_data return timestamps, within the same stage/test.',
            'batch_span_seconds': '(stop_sample-start_sample)/fs; sample duration, not transport latency.',
            'window_backlog_seconds': 'Saved lag_seconds: (latest received sample end-window stop)/fs.',
            'output_age_at_read_seconds': 'Frame prediction_read_end minus publication time of the result read under the lock; frame-weighted.',
            'first_display_wait_seconds': 'First feedback-enabled swap_after using this prediction ID minus publication_time; software only.',
            'window_batch_return_to_classification_seconds': 'Classification start minus get_return of the batch containing the final required sample; includes buffering/filtering/scheduling, not ADC latency.',
            'batch_to_decoder_start_seconds': 'Decoder processing start minus get_return of the batch containing the final sample in that decoder batch.',
            'publication_gap_seconds': 'Between successive published results in one test, regardless of label changes.',
        }, acquisition={}, decoding={}, tests=[], observations=[], missing_inputs=[])
    stops = [int(b['stop_sample']) for b in batches]
    ordered = all(a <= b for a, b in zip(stops, stops[1:]))
    def containing(stop):
        if not ordered:
            return None
        k = bisect_left(stops, int(stop))
        if k < len(batches) and int(batches[k]['start_sample']) < int(stop) <= stops[k]:
            return batches[k]
        return None

    report['acquisition']['sample_index_discontinuities'] = sum(
        int(b['start_sample']) != int(a['stop_sample']) for a, b in zip(batches, batches[1:]))
    report['acquisition']['reported_drop_events_max'] = max((int(b['drop_events']) for b in batches), default=None)
    report['acquisition']['stages'] = {}
    for stage in sorted({stage_name(b) for b in batches}):
        group = [b for b in batches if stage_name(b) == stage]
        intervals = [float(b['get_return'])-float(a['get_return'])
                     for a, b in zip(batches, batches[1:])
                     if stage_name(a) == stage_name(b) == stage and a.get('test_id') == b.get('test_id')]
        report['acquisition']['stages'][stage] = dict(
            batch_count=len(group), batch_samples=stats([int(b['stop_sample'])-int(b['start_sample']) for b in group]),
            batch_span_seconds=stats([(int(b['stop_sample'])-int(b['start_sample']))/fs for b in group]),
            batch_interval_seconds=stats(intervals),
            snapshot_read_seconds=stats([difference(b, 'snapshot_after', 'snapshot_before') for b in group]),
            return_to_ring_publication_seconds=stats([difference(b, 'publish_time', 'get_return') for b in group]))

    report['decoding']['stages'] = {}
    for stage in sorted({stage_name(b) for b in decoder_batches}):
        group = [b for b in decoder_batches if stage_name(b) == stage]
        waits = []
        for b in group:
            source = containing(b['stop'])
            start = number(b, 'processing_start')
            if source and start is not None:
                waits.append(start-float(source['get_return']))
        report['decoding']['stages'][stage] = dict(batch_count=len(group),
            processing_seconds=stats([number(b, 'processing_seconds') for b in group]),
            filtering_and_epoch_build_seconds=stats([difference(b, 'epochs_ready', 'processing_start') for b in group]),
            backlog_seconds=stats([float(b['backlog_samples'])/fs for b in group]),
            batch_to_decoder_start_seconds=stats(waits))

    by_id = {int(p['prediction_id']): p for p in predictions if p.get('prediction_id') is not None}
    duplicates = sum(p.get('prediction_id') is not None for p in predictions)-len(by_id)
    report['association'] = dict(duplicate_prediction_ids=duplicates, frame_reference_mismatches=0,
        frames_with_prediction_id=sum(number(f, 'read_prediction_id') is not None for f in frames),
        prediction_records_with_id=sum(p.get('prediction_id') is not None for p in predictions))
    first_display = {}
    for f in frames:
        pid = number(f, 'read_prediction_id')
        if pid is None or pid == 0:
            continue
        p = by_id.get(int(pid))
        if (p is None or p.get('publication_time') is None or int(f['test_id']) != p['test_id']
                or number(f, 'read_prediction_time') != p['publication_time']
                or (f.get('feedback_mode', 'prediction_label') != 'cue_progress_v1'
                    and number(f, 'feedback_enabled') == 1 and int(f['displayed_prediction']) != p['prediction'])):
            report['association']['frame_reference_mismatches'] += 1
            continue
        if number(f, 'feedback_enabled') == 1 and f.get('feedback_mode', 'prediction_label') != 'cue_progress_v1':
            first_display.setdefault(int(pid), float(f['swap_after']))

    for test in summary.get('tests', []):
        tid = test['test_id']
        pp = [p for p in predictions if p['test_id'] == tid]
        published = sorted([p for p in pp if p['publication_time'] is not None], key=lambda p: p['publication_time'])
        ff = [f for f in frames if f['stage'] == 'online' and int(f['test_id']) == tid]
        begin, end = test.get('online_start'), test.get('online_end')
        times = [p['publication_time'] for p in published]
        gaps = [b-a for a, b in zip(times, times[1:])]
        initial = times[0]-begin if times and begin is not None else None
        tail = end-times[-1] if times and end is not None else None
        empty_duration = end-begin if not times and begin is not None and end is not None else None
        intervals = gaps+[v for v in (initial, tail, empty_duration) if v is not None]
        ages = [difference(f, 'prediction_read_end', 'read_prediction_time') for f in ff
                if (number(f, 'read_prediction_id') or 0) > 0]
        waits = []
        for p in pp:
            source = containing(p['stop'])
            start = number(p, 'classification_start')
            if source and start is not None:
                waits.append(start-float(source['get_return']))
        ids_complete = all(p.get('prediction_id') is not None for p in published)
        frames_linked = bool(ff) and all(number(f, 'read_prediction_id') is not None for f in ff)
        linked = ids_complete and frames_linked
        display_waits = [first_display[p['prediction_id']]-p['publication_time'] for p in published
                         if p.get('prediction_id') in first_display]
        dt = [float(b['swap_after'])-float(a['swap_after']) for a, b in zip(ff, ff[1:])]
        report['tests'].append(dict(test_id=tid, method=test['method'], prediction_records=len(pp),
            published_count=len(published), skipped_count=len(pp)-len(published),
            classification_seconds=stats([difference(p, 'classification_end', 'classification_start') for p in pp]),
            window_backlog_seconds=stats([p['lag_seconds'] for p in pp]),
            window_batch_return_to_classification_seconds=stats(waits),
            publication_gap_seconds=stats(gaps), first_publication_wait_seconds=initial,
            tail_without_new_publication_seconds=tail, no_publications_duration_seconds=empty_duration,
            longest_no_new_publication_seconds=max(intervals, default=None),
            output_age_at_read_seconds=stats(ages),
            frames_before_first_prediction=sum(number(f, 'read_prediction_id') == 0 for f in ff) if frames_linked else None,
            feedback_enabled=cfg.get('feedback', True),
            publications_used_in_feedback=len(display_waits) if linked and summary.get('feedback_mode') != 'cue_progress_v1' else None,
            publications_not_used_in_feedback=len(published)-len(display_waits) if linked and summary.get('feedback_mode') != 'cue_progress_v1' else None,
            first_display_wait_seconds=stats(display_waits),
            frame_interval_seconds=stats(dt), long_frame_intervals=sum(d > 1.5/cfg['refresh_rate'] for d in dt)))
    if any('batch_id' not in b or 'stage' not in b for b in batches):
        report['observations'].append('Legacy acquisition log: stage grouping/explicit batch IDs unavailable.')
    if summary.get('feedback_mode') == 'cue_progress_v1':
        report['observations'].append('Correct-time progress feedback: prediction labels are not displayed. First-label-display latency is not applicable; inspect feedback_summary.json and per-frame feedback fields.')
    if any('prediction_id' not in p for p in predictions) or any('read_prediction_id' not in f for f in frames):
        report['observations'].append('Legacy prediction/frame logs: exact prediction-to-frame association unavailable; not inferred from label equality.')
    if any('classification_start' not in p for p in predictions):
        report['observations'].append('Legacy prediction log: per-classification timestamps unavailable.')
    if report['association']['frame_reference_mismatches'] or duplicates:
        report['observations'].append('Prediction/frame association inconsistencies found; inspect association counts.')
    return report


def write_pipeline_report(run):
    """Read saved artifacts only; called after worker shutdown and frame saving."""
    run = Path(run)
    missing = []
    def read(name, default):
        path = run/name
        if not path.exists():
            missing.append(name)
            return default
        if path.suffix == '.csv':
            with path.open(encoding='utf-8-sig', newline='') as f:
                return list(csv.DictReader(f))
        return json.loads(path.read_text(encoding='utf-8-sig'))
    summary = read('summary.json', None)
    if summary is None:
        raise ValueError('summary.json is required')
    report = summarize(summary, read('batches.csv', []), read('decoder_batches.csv', []),
                       read('predictions.json', []), read('frames.csv', []))
    report['missing_inputs'] = missing
    (run/'pipeline_timing_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    lines = ['Pipeline timing: observation only; durations in seconds.', report['interpretation'],
             'No runtime expiration, output suppression, smoothing or window changes.',
             f"Association: {report['association']}"]
    for t in report['tests']:
        lines.append(f"Test {t['test_id']} {t['method']}: published={t['published_count']}, skipped={t['skipped_count']}, "
                     f"longest_no_new_publication={t['longest_no_new_publication_seconds']}, "
                     f"classification_p95={t['classification_seconds']['p95']}, "
                     f"output_age_p95={t['output_age_at_read_seconds']['p95']}, "
                     f"first_display_wait_p95={t['first_display_wait_seconds']['p95']}")
    lines.extend(report['observations'])
    if missing:
        lines.append('Missing inputs: '+', '.join(missing))
    (run/'pipeline_timing_summary.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    write_pipeline_report(args.run)
    print(args.run/'pipeline_timing_summary.json')
