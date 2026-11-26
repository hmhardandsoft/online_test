"""Audit one same-frequency phase-coded online run without changing the recorded experiment.

Run: python validate_online_run.py online_results/RUN
Only load frozen_model.joblib from your own experiment (joblib uses pickle).
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
import scipy
import sklearn
from scipy.linalg import eigh
from scipy.signal import butter, iirnotch, sosfilt, tf2sos
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from threadpoolctl import threadpool_limits

from online_core import (Config, EpochStream, METHODS,
                         TRAIN, ONLINE, WARMUP, metadata_columns)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def write_csv(path, rows, fields=None):
    fields = fields or (list(rows[0]) if rows else [])
    with Path(path).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class Audit:
    def __init__(self):
        self.checks = {}

    def check(self, name, passed, detail="", severity="error"):
        item = self.checks.setdefault(name, dict(name=name, status="pass", failures=0, examples=[]))
        if not passed:
            item["status"] = "fail" if severity == "error" else "warning"
            item["failures"] += 1
            if len(item["examples"]) < 5:
                item["examples"].append(str(detail))
        return bool(passed)

    def skip(self, name, reason):
        self.checks[name] = dict(name=name, status="not_checked", reason=reason)


def held(changes, t):
    """Right-continuous output; preserve input order for equal timestamps."""
    answer = 0
    for when, label in changes:
        if when > t:
            break
        answer = int(label)
    return answer


def timeline(cues, predictions, start, stop):
    points = sorted({start, stop, *[t for t, _ in cues if start < t < stop],
                     *[t for t, _ in predictions if start < t < stop]})
    return [(a, b, held(cues, a), held(predictions, a)) for a, b in zip(points, points[1:])]


def switch_times(cues, start, stop):
    result, previous = [], 0
    for t, label in cues:
        if start <= t < stop and previous > 0 and label > 0 and label != previous:
            result.append((t, previous, label))
        previous = label
    return result


def independent_accuracy(cues, predictions, start, stop, cued=True):
    """Integrate disjoint intervals independently of online_core.time_accuracy."""
    duration = max(0., stop-start)
    switches = switch_times(cues, start, stop) if cued else []
    masks = []
    for t, _, _ in switches:
        end = min(stop, t+.6)
        if masks and t <= masks[-1][1]:
            masks[-1][1] = max(masks[-1][1], end)
        else:
            masks.append([t, end])
    correct = excluded_correct = 0.
    for a, b, cue, pred in timeline(cues, predictions, start, stop):
        if cue > 0 and cue == pred:
            correct += b-a
            excluded_correct += sum(max(0., min(b, e)-max(a, s)) for s, e in masks)
    excluded = sum(e-s for s, e in masks)
    retained = duration-excluded
    return dict(duration_seconds=duration,
                correct_seconds=correct if cued and duration > 0 else None,
                time_accuracy=correct/duration if cued and duration > 0 else None,
                switch_excluded_600ms=dict(
                    exclusion_seconds=.6, switch_count=len(switches), excluded_seconds=excluded,
                    excluded_correct_seconds=excluded_correct if cued and duration > 0 else None,
                    duration_seconds=retained,
                    correct_seconds=correct-excluded_correct if cued and duration > 0 else None,
                    time_accuracy=(correct-excluded_correct)/retained if cued and retained > 0 else None))


def switch_analysis(cues, predictions, start, stop, offsets, hold_seconds):
    switches = switch_times(cues, start, stop)
    rows, values = [], [[] for _ in offsets]
    segments = timeline(cues, predictions, start, stop)
    for i, (when, before, after) in enumerate(switches):
        end = switches[i+1][0] if i+1 < len(switches) else stop
        correct_start, recovery = None, None
        for a, b, cue, pred in segments:
            a, b = max(a, when), min(b, end)
            if b <= a:
                continue
            if cue == after and pred == after:
                if correct_start is None:
                    correct_start = a
                if b-correct_start >= hold_seconds-1e-9:
                    recovery = correct_start-when
                    break
            else:
                correct_start = None
        previous_switch = switches[i-1][0] if i else start
        for j, offset in enumerate(offsets):
            at = when+offset
            if max(start, previous_switch) <= at < end:
                values[j].append(int(held(predictions, at) == held(cues, at)))
        rows.append(dict(switch_index=i, time=when, before_label=before, after_label=after,
                         available_seconds=end-when, recovered=recovery is not None,
                         recovery_onset_seconds=recovery,
                         recovery_confirmed_seconds=None if recovery is None else recovery+hold_seconds))
    curve = [dict(offset_seconds=float(t), switch_count=len(v),
                  accuracy=float(np.mean(v)) if v else None) for t, v in zip(offsets, values)]
    return rows, curve


def independent_scores(models, final, x, cfg):
    """Explicit linear decisions / Pearson correlations, independent of predict()."""
    if final is not None:
        z = np.concatenate([(m.coef_ @ x[b].ravel()+m.intercept_)
                            for b, m in enumerate(models)])
        raw = final.coef_ @ z+final.intercept_
        return np.array([-raw[0]/2, raw[0]/2]) if cfg.task_m == 2 else raw
    result = np.zeros(cfg.task_m)
    for b, model in enumerate(models):
        for c, template in enumerate(model.templates):
            w = model.weights.T if model.ensemble else model.weights[:, c]
            a, d = (w @ x[b]).ravel(), (w @ template).ravel()
            result[c] += ((b+1)**-1.25+.25)*np.corrcoef(a, d)[0, 1]
    return result


def canonical_config(value):
    return json.loads(json.dumps(value.to_dict() if isinstance(value, Config) else value))


def audit_fit(audit, cfg, samples, labels, models, refit, rtol, atol):
    """Check every group; refit one band/group at a time to bound extra memory."""
    for method, bank in models.items():
        audit.check("frozen_model_configuration", canonical_config(bank.cfg) ==
                    canonical_config(Config(**{**cfg.to_dict(), "method": method})), method)
        audit.check("frozen_model_state", bank.frozen and len(bank.banks) == len(samples), method)
        for key, group in enumerate(samples):
            print(f"  fitting audit {method} edge {key+1}/{len(samples)}", flush=True)
            x, y = np.stack(group), np.asarray(labels[key])
            submodels, final = bank.banks[key]
            audit.check("band_count", len(submodels) == len(cfg.bands), (method, key))
            stacked = []
            for b, model in enumerate(submodels):
                context = (method, key, b)
                if method == "Aug_FB_LDA":
                    flat = x[:, b].reshape(len(x), -1)
                    audit.check("lda_feature_dimension", model.n_features_in_ == flat.shape[1], context)
                    audit.check("lda_class_order", np.array_equal(model.classes_, np.arange(cfg.task_m)), context)
                    if refit:
                        fitted = LDA(solver="lsqr", shrinkage="auto").fit(flat, y)
                        audit.check("lda_refit_parameters", np.allclose(fitted.coef_, model.coef_, rtol=rtol, atol=atol)
                                    and np.allclose(fitted.intercept_, model.intercept_, rtol=rtol, atol=atol), context)
                        decision = fitted.decision_function(flat)
                        stacked.append(decision[:, None] if decision.ndim == 1 else decision)
                else:
                    audit.check("trca_ensemble_mode", model.ensemble == (method == "Aug_FB_eTRCA"), context)
                    for c in range(cfg.task_m):
                        trials = x[y == c, b]
                        audit.check("trca_template_mean", np.allclose(model.templates[c], trials.mean(0),
                                    rtol=rtol, atol=atol), (*context, c))
                        if refit:
                            dc = trials-trials.mean(2, keepdims=True)
                            # Independent trial-by-trial construction of the matrices.
                            total = sum(dc)
                            q = sum(t @ t.T for t in dc)+np.eye(dc.shape[1])*1e-9
                            s = total @ total.T+np.eye(dc.shape[1])*1e-9
                            top = eigh(s, q, eigvals_only=True)[-1]
                            w = model.weights[:, c]
                            residual = np.linalg.norm(s @ w-top*(q @ w))
                            scale = np.linalg.norm(s @ w)+abs(top)*np.linalg.norm(q @ w)
                            audit.check("trca_top_eigenvector", residual <= atol+rtol*scale, (*context, c))
            if method == "Aug_FB_LDA":
                audit.check("lda_final_classes", np.array_equal(final.classes_, np.arange(cfg.task_m)), key)
                if refit:
                    fitted = LDA(solver="lsqr", shrinkage="auto").fit(np.concatenate(stacked, axis=1), y)
                    audit.check("lda_final_refit", np.allclose(fitted.coef_, final.coef_, rtol=rtol, atol=atol)
                                and np.allclose(fitted.intercept_, final.intercept_, rtol=rtol, atol=atol), key)
            else:
                audit.check("trca_no_final_lda", final is None, (method, key))
    if not refit:
        audit.skip("full_refit", "--skip-refit: template/shape checks only; fitting not fully checked")


def compare_metrics(audit, actual, expected, prefix):
    for name, value in actual.items():
        key = prefix+"."+name
        other = expected.get(name)
        if isinstance(value, dict):
            if audit.check("summary_metrics", isinstance(other, dict), key):
                compare_metrics(audit, value, other, key)
        else:
            ok = other is None if value is None else (
                other is not None and np.isclose(value, other, rtol=1e-8, atol=1e-7))
            audit.check("summary_metrics", ok, f"{key}: recomputed={value}, saved={other}")


def validate_run(run, output, *, refit=True, rtol=1e-5, atol=1e-7,
                 before=.3, after=2., step=.025, hold_seconds=.2):
    run, output = Path(run).resolve(), Path(output).resolve()
    if output == run:
        raise ValueError("Use a separate output directory")
    output.mkdir(parents=True, exist_ok=True)
    audit = Audit()
    report = dict(run=str(run), refit=refit, rtol=rtol, atol=atol,
                  software=dict(python=platform.python_version(), numpy=np.__version__,
                                scipy=scipy.__version__, sklearn=sklearn.__version__),
                  interpretation="Computational consistency and descriptive performance; software timestamps, not physical light/ADC onset.")
    try:
        print("Reading run and checking schema", flush=True)
        saved_cfg = read_json(run/"config.json")
        if "target_frequencies" in saved_cfg or "phase_key_scheme" in saved_cfg:
            raise ValueError("This validator requires same-frequency phase-coded recordings")
        cfg = Config(**saved_cfg).validate()
        summary, training = read_json(run/"summary.json"), read_json(run/"training.json")
        events, predictions = read_json(run/"events.json"), read_json(run/"predictions.json")
        audit.check("summary_config", canonical_config(summary["config"]) == canonical_config(cfg))
        audit.check("run_completed", summary.get("completed") and summary.get("error") is None,
                    summary.get("error"), "warning")
        audit.check("human_data", not summary.get("simulated"), "Synthetic data: no human performance conclusion", "warning")
        audit.check("model_frozen", summary.get("model_frozen") and training.get("frozen"))
        report["lda_feature_rate_hz"] = cfg.fs/cfg.decimation
        with np.load(run/"recording.npz", allow_pickle=False) as recording:
            eeg, states = recording["eeg"], recording["states"]
            columns = recording["metadata_columns"].tolist()
            meta = recording["metadata"][:, [columns.index(c) for c in metadata_columns(cfg.task_m)]]
            state_columns = recording["state_columns"].tolist()
            if not (eeg.ndim == states.ndim == meta.ndim == 2 and len(eeg) == len(states) == len(meta)):
                raise ValueError("EEG/states/metadata row mismatch")
            audit.check("sampling_rate", float(recording["fs"]) == cfg.fs)
        if not np.isfinite(eeg).all() or not np.isfinite(meta).all() or not np.isfinite(states).all():
            raise ValueError("Nonfinite recording values")
        audit.check("state_label_alignment", np.array_equal(states[:, state_columns.index("true_label")], meta[:, 0]))
        audit.check("state_intensity_alignment", np.array_equal(
            states[:, [state_columns.index(f"intensity_{c+1}") for c in range(cfg.task_m)]], meta[:, 5:5+cfg.task_m]))
        audit.check("sample_validity", np.all(meta[:, 4] == 1), "Invalid samples in saved recording")
        report["raw_samples"] = len(eeg)
        elapsed = (states[:, state_columns.index("cue_elapsed_sec")].copy()
                   if "cue_elapsed_sec" in state_columns else None)
        if elapsed is None:
            audit.skip("training_skip_seconds", "cue_elapsed_sec missing from states")
        del states
        # Rational frame phase, independent of the stimulator implementation.
        frames = meta[:, 6+cfg.task_m].astype(int)
        stimulus = meta[:, 5+cfg.task_m].astype(int)
        active = stimulus > 0
        phase_step = Fraction(str(cfg.frequency))/int(cfg.refresh_rate)
        denominator = phase_step.denominator*cfg.task_m
        for c in range(cfg.task_m):
            ticks = frames[active]*phase_step.numerator*cfg.task_m+c*phase_step.denominator
            expected = 2*(ticks % denominator) < denominator
            audit.check("stimulus_intensity_formula", np.array_equal(meta[active, 5+c], expected), c+1)
        # Decoder may stop before the acquisition tail. Replay its actual consumed prefix.
        with (run/"decoder_batches.csv").open(encoding="utf-8-sig", newline="") as handle:
            batches = list(csv.DictReader(handle))
        consumed = 0
        for b in batches:
            audit.check("decoder_batch_continuity", int(b["start"]) == consumed, b)
            consumed = int(b["stop"])
        if not 0 < consumed <= len(eeg):
            raise ValueError("Invalid or missing decoder consumed range")
        report["decoder_consumed_samples"] = consumed
        if (run/"batches.csv").exists():
            with (run/"batches.csv").open(encoding="utf-8-sig", newline="") as handle:
                acquisition = list(csv.DictReader(handle))
            audit.check("acquisition_drops", all(int(b["drop_events"]) == 0 for b in acquisition))
        else:
            audit.skip("acquisition_drops", "batches.csv missing")
        bundle = joblib.load(run/"frozen_model.joblib")
        audit.check("bundle_config", canonical_config(bundle["config"]) == canonical_config(cfg))
        models = bundle["models"]
        if set(models) != set(METHODS):
            raise ValueError("Expected all three frozen models")
        tests = {int(t["test_id"]): t for t in summary["tests"]}
        audit.check("test_identity", len(tests) == len(summary["tests"]) == 3
                    and sorted(t["method"] for t in tests.values()) == sorted(METHODS))
        records = {}
        for i, p in enumerate(predictions):
            key = (p["stimulus_id"], p["edge_sample"], p["edge"]-1)
            audit.check("prediction_event_unique", key not in records, key)
            records[key] = (i, p)
        samples, labels = [[] for _ in range(cfg.task_m)], [[] for _ in range(cfg.task_m)]
        rebuilt_index, replay_rows, found = [], [], set()
        filter_probes = {}
        stream, no_labels = EpochStream(cfg), EpochStream(cfg)
        print("Reconstructing windows and replaying frozen predictions", flush=True)
        for start in range(0, consumed, 4096):
            stop = min(start+4096, consumed)
            part = meta[start:stop]
            changed = part.copy()
            changed[np.isin(changed[:, 2], (ONLINE, WARMUP)), 0] = 0
            epochs = stream.feed(eeg[start:stop], part)
            control = no_labels.feed(eeg[start:stop], changed)
            signature = lambda e: (e.stimulus_id, e.edge_sample, e.edge, e.start, e.stop)
            audit.check("test_label_independence", [signature(e) for e in epochs] == [signature(e) for e in control])
            audit.check("test_label_features", len(epochs) == len(control) and
                        all(np.array_equal(a.x, b.x) for a, b in zip(epochs, control)))
            for e in epochs:
                filter_probes.setdefault((e.training, e.edge), (e.start, e.stop, e.x))
                audit.check("window_geometry", e.stop-e.start == cfg.window_size and
                            e.start == e.edge_sample-cfg.window_size//2, signature(e))
                if e.training:
                    rows = meta[e.start:e.stop]
                    audit.check("training_no_test_leakage", np.all(rows[:, 2] == TRAIN)
                                and np.all(rows[:, 1] == 1) and np.all(rows[:, 4] == 1)
                                and np.all(rows[:, 0] == e.label+1)
                                and np.all(rows[:, 3] == e.segment), signature(e))
                    if elapsed is not None:
                        audit.check("training_skip_seconds", np.all(elapsed[e.start:e.stop] >= cfg.skip_seconds-1e-7), signature(e))
                    samples[e.edge].append(e.x)
                    labels[e.edge].append(e.label)
                    rebuilt_index.append([e.edge, e.label, e.segment, e.edge_sample, e.start, e.stop])
                else:
                    key = (e.stimulus_id, e.edge_sample, e.edge)
                    if not audit.check("online_event_logged", key in records, key):
                        continue
                    i, p = records[key]
                    found.add(key)
                    expected = dict(edge=e.edge+1, edge_sample=e.edge_sample,
                                    start=e.start, stop=e.stop, test_id=e.test_id)
                    event_ok = all(p.get(k) == v for k, v in expected.items())
                    audit.check("prediction_window_mapping", event_ok, i)
                    method = tests[e.test_id]["method"]
                    audit.check("prediction_method", p["method"] == method, i)
                    label, score = models[method].predict(e.edge, e.x)
                    independent = independent_scores(*models[method].banks[e.edge], e.x, cfg)
                    audit.check("independent_scoring", np.allclose(score, independent, rtol=rtol, atol=atol), i)
                    delta, matches = None, None
                    if p["scores"] is not None:
                        delta = float(np.max(np.abs(score-np.asarray(p["scores"]))))
                        matches = bool(np.allclose(score, p["scores"], rtol=rtol, atol=atol)
                                       and label+1 == p["prediction"])
                        audit.check("frozen_prediction_replay", matches, f"row={i}, max_delta={delta}")
                    published = p["publication_time"] is not None
                    audit.check("publication_status", (p["status"] == "published") == published and
                                p["status"] in ("published", "skipped_stale_or_ended"), i)
                    if published:
                        test = tests[e.test_id]
                        audit.check("publication_bounds", test["online_start"] <= p["publication_time"] <= test["online_end"], i)
                        audit.check("publication_lag", 0 <= p["lag_seconds"] <= cfg.max_prediction_lag_seconds, i)
                        audit.check("published_scores_present", p["scores"] is not None, i)
                    replay_rows.append(dict(record_index=i, test_id=e.test_id, method=method,
                        edge=e.edge+1, edge_sample=e.edge_sample,
                        status=p["status"], saved_prediction=p["prediction"], replay_prediction=label+1,
                        max_score_error=delta, scores_match=matches))
        audit.check("all_predictions_reconstructed", found == set(records), list(set(records)-found)[:5])
        expected_index_cols = ["edge_zero_based", "class_zero_based", "segment", "edge_sample", "start", "stop"]
        audit.check("training_index_schema", training["index_columns"] == expected_index_cols)
        audit.check("training_index_reconstruction", training["windows"] == rebuilt_index)
        counts = np.array([np.bincount(y, minlength=cfg.task_m) for y in labels])
        audit.check("training_counts", np.array_equal(counts, training["counts"]))
        enough = audit.check("training_class_coverage", np.all(counts >= cfg.min_samples), counts.tolist())
        count_rows = [dict(edge=k+1, label=c+1, count=int(counts[k, c]))
                      for k in range(cfg.task_m) for c in range(cfg.task_m)]
        write_csv(output/"training_counts.csv", count_rows)
        write_csv(output/"prediction_replay.csv", sorted(replay_rows, key=lambda x: x["record_index"]))
        for method, bank in models.items():
            audit.check("frozen_training_counts", np.array_equal(bank.counts, counts), method)
            audit.check("frozen_training_index", json.loads(json.dumps(bank.training_index)) == rebuilt_index, method)
        # A full-array causal filter reference checks streaming state and decimation
        # at the first training and test window of every observed edge condition.
        reference = eeg[:consumed, cfg.eeg_channels].copy()
        if cfg.enable_rereference:
            reference -= eeg[:consumed, cfg.reference_channels].mean(1, keepdims=True)
        if cfg.enable_notch:
            numerator, denominator = iirnotch(cfg.notch_hz, cfg.notch_q, fs=cfg.fs)
            reference = sosfilt(tf2sos(numerator, denominator), reference, axis=0)
        for b, band in enumerate(cfg.bands):
            filtered = sosfilt(butter(cfg.filter_order, band, btype="bandpass", fs=cfg.fs, output="sos"), reference, axis=0)
            for probe_key, (a, z, x) in filter_probes.items():
                first = a+(-a % cfg.decimation)
                audit.check("continuous_filter_reference", np.allclose(filtered[first:z:cfg.decimation].T,
                            x[b], rtol=rtol, atol=atol), (b, probe_key))
        report["filter_probe_count"] = len(filter_probes)
        del reference, filtered, filter_probes
        if enough:
            audit_fit(audit, cfg, samples, labels, models, refit, rtol, atol)
        else:
            audit.skip("full_refit", "Incomplete reconstructed training groups")
        print("Recomputing time accuracy and switch-locked performance", flush=True)
        metrics, switches, curves, confusion = [], [], [], []
        offsets = np.arange(-before, after+step*.01, step)
        for tid, test in tests.items():
            begin, end = test["online_start"], test["online_end"]
            if begin is None or end is None or end <= begin:
                audit.skip(f"test_{tid}_performance", "No valid scored interval")
                continue
            cue_events = [e for e in events if e["stage"] == "online" and e["test_id"] == tid]
            published = [p for p in predictions if p["test_id"] == tid and p["publication_time"] is not None]
            if not published:
                audit.skip(f"test_{tid}_published_replay", "No published predictions to compare")
            audit.check("cue_method", all(e["method"] == test["method"] for e in cue_events), tid)
            cues = [(e["time"], e["cue"]) for e in cue_events]
            preds = [(p["publication_time"], p["prediction"]) for p in published]
            audit.check("time_order", cues == sorted(cues, key=lambda z: z[0]) and
                        preds == sorted(preds, key=lambda z: z[0]), tid)
            cues.sort(key=lambda z: z[0]); preds.sort(key=lambda z: z[0])
            cued = cfg.online_mode == "cued"
            if cued:
                audit.check("cue_coverage", bool(cues) and cues[0][0] <= begin and
                            all(1 <= c <= cfg.task_m for _, c in cues), tid)
            audit.check("prediction_label_range", all(1 <= c <= cfg.task_m for _, c in preds), tid)
            audit.check("prediction_count", test["prediction_count"] == len(preds), tid)
            result = independent_accuracy(cues, preds, begin, end, cued)
            comparable = dict(result)
            if "switch_excluded_600ms" not in test:
                comparable.pop("switch_excluded_600ms")
                audit.check("legacy_summary_without_mask", False,
                            f"test {tid}: masked metric computed but absent in saved summary", "warning")
            compare_metrics(audit, comparable, test, f"test_{tid}")
            result.update(test_id=tid, method=test["method"], prediction_count=len(preds))
            if cued:
                sr, cr = switch_analysis(cues, preds, begin, end, offsets, hold_seconds)
                for rows in (sr, cr):
                    for row in rows:
                        row.update(test_id=tid, method=test["method"])
                switches.extend(sr); curves.extend(cr)
                recovered = [s["recovery_onset_seconds"] for s in sr if s["recovered"]]
                result.update(switch_count=len(sr), recovered_count=len(recovered),
                    unrecovered_count=len(sr)-len(recovered),
                    median_recovery_onset_seconds=float(np.median(recovered)) if recovered else None)
                matrix = np.zeros((cfg.task_m, cfg.task_m+1))
                for a, b, cue, pred in timeline(cues, preds, begin, end):
                    if 1 <= cue <= cfg.task_m and 0 <= pred <= cfg.task_m:
                        matrix[cue-1, pred] += b-a
                for c in range(cfg.task_m):
                    for p in range(cfg.task_m+1):
                        confusion.append(dict(test_id=tid, method=test["method"], cue=c+1,
                                              prediction=p, seconds=float(matrix[c, p])))
            metrics.append(result)
        report["performance"] = metrics
        report["switch_parameters"] = dict(before_seconds=before, after_seconds=after,
            step_seconds=step, correct_hold_seconds=hold_seconds,
            recovery_definition="Onset of first continuously correct interval lasting hold_seconds; failures retained, no imputation.",
            curve_definition="Held published output vs current cue; clip at adjacent switches and test boundaries; counts vary by offset.")
        write_json(output/"metrics.json", metrics)
        write_csv(output/"switch_events.csv", switches, ["switch_index", "time", "before_label", "after_label",
            "available_seconds", "recovered", "recovery_onset_seconds", "recovery_confirmed_seconds", "test_id", "method"])
        write_csv(output/"switch_curve.csv", curves, ["offset_seconds", "switch_count", "accuracy", "test_id", "method"])
        write_csv(output/"confusion_seconds.csv", confusion, ["test_id", "method", "cue", "prediction", "seconds"])
    except Exception as exc:
        audit.check("validation_execution", False, f"{type(exc).__name__}: {exc}")
    report["checks"] = list(audit.checks.values())
    report["status"] = ("fail" if any(c["status"] == "fail" for c in report["checks"]) else
                        "incomplete" if any(c["status"] == "not_checked" for c in report["checks"]) else
                        "pass_with_warnings" if any(c["status"] == "warning" for c in report["checks"]) else "pass")
    write_json(output/"validation_report.json", report)
    lines = [f"Same-frequency run validation: {report['status']}", f"Input: {run}",
             "Score reference: held decoder publication, not physical screen onset."]
    for item in report["checks"]:
        lines.append(f"[{item['status']}] {item['name']}: {item.get('failures', 0)} failures")
        lines.extend("  "+str(s) for s in item.get("examples", []))
        if "reason" in item:
            lines.append("  "+item["reason"])
    (output/"validation_report.txt").write_text("\n".join(lines), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="One ssvep_online result directory")
    parser.add_argument("--output", type=Path, help="Default: RUN/validation_online")
    parser.add_argument("--skip-refit", action="store_true", help="Skip expensive refitting; report is incomplete")
    parser.add_argument("--before", type=float, default=.3)
    parser.add_argument("--after", type=float, default=2.)
    parser.add_argument("--step", type=float, default=.025)
    parser.add_argument("--hold-seconds", type=float, default=.2)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--atol", type=float, default=1e-7)
    args = parser.parse_args(argv)
    if min(args.step, args.hold_seconds) <= 0 or min(args.before, args.after, args.rtol, args.atol) < 0:
        parser.error("Require positive step/hold and nonnegative ranges/tolerances")
    with threadpool_limits(limits=1):
        report = validate_run(args.run, args.output or args.run/"validation_online",
            refit=not args.skip_refit, rtol=args.rtol, atol=args.atol,
            before=args.before, after=args.after, step=args.step, hold_seconds=args.hold_seconds)
    print(f"Validation: {report['status']}; output: {args.output or args.run/'validation_online'}")
    return 1 if report["status"] == "fail" else 2 if report["status"] == "incomplete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
