"""Known-answer timelines and end-to-end corruption detection on synthetic runs."""
import contextlib
import io
import shutil
import uuid
from fractions import Fraction
import unittest
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from online_core import (Config, EpochStream, EdgeModelBank,
                         TRAIN, ONLINE, WARMUP, END, METHODS, fit_all_methods, metadata_columns, time_accuracy)
from validate_online_run import (validate_run, write_json, write_csv, read_json,
                                    independent_accuracy, switch_analysis)


@contextlib.contextmanager
def temporary_run():
    workspace = Path(__file__).resolve().parent
    root = workspace/("smoke_validation_"+uuid.uuid4().hex)
    root.mkdir()
    try:
        yield root
    finally:
        if root.resolve().parent != workspace or not root.name.startswith("smoke_validation_"):
            raise RuntimeError("Unsafe test cleanup path")
        shutil.rmtree(root)


def make_run(root, task_m=2, refresh_rate=120, cued=True):
    cfg = Config(task_m=task_m, bands=((5., 95.),), eeg_channels=(0, 2),
                 reference_channels=(1, 7), min_samples=2, refresh_rate=refresh_rate, online_mode="cued" if cued else "uncued",
                 skip_seconds=.1).validate()
    phase_step = Fraction(str(cfg.frequency))/cfg.refresh_rate
    denominator = phase_step.denominator*task_m
    def intensities(frame):
        return [float(2*((frame*phase_step.numerator*task_m+c*phase_step.denominator) % denominator) < denominator)
                for c in range(task_m)]
    fs, origin = cfg.fs, 100.
    chunks, events, tests = [], [], []
    segment = 0

    def append(seconds, stage, label, stim_id, frame_start, test_id, elapsed_start=0):
        nonlocal segment
        segment += 1
        n = round(seconds*fs)
        rows = np.zeros((n, len(metadata_columns(task_m))))
        frames = frame_start+np.floor(np.arange(n)*cfg.refresh_rate/fs).astype(int)
        elapsed = elapsed_start+np.arange(n)/fs
        rows[:, 0] = label
        rows[:, 1] = (elapsed >= cfg.skip_seconds) & (stage == TRAIN)
        rows[:, 2:5] = [stage, segment, 1]
        if stim_id:
            rows[:, 5:5+task_m] = [intensities(f) for f in frames]
        rows[:, 5+task_m] = stim_id
        rows[:, 6+task_m] = frames if stim_id else -1
        rows[:, 7+task_m] = test_id
        chunks.append((rows, elapsed))

    for label in range(1, task_m+1):
        append(3., TRAIN, label, 1, (label-1)*3*cfg.refresh_rate, 0)
    append(.2, END, 0, 0, 0, 0)
    for tid, method in enumerate(METHODS, 1):
        append(.1, WARMUP, 1, tid+1, 0, tid)
        begin = origin+sum(len(m) for m, _ in chunks)/fs
        for index, label in enumerate((1, 2, 1) if cued else (0, 0, 0)):
            events.append(dict(time=begin+index*.5, stage="online", cue=label,
                               test_id=tid, method=method))
            append(.5, ONLINE, label, tid+1, round((.1+index*.5)*cfg.refresh_rate), tid)
        tests.append(dict(test_id=tid, method=method, online_start=begin, online_end=begin+1.5))
        append(.2, END, 0, 0, 0, 0)
    meta = np.concatenate([m for m, _ in chunks])
    elapsed = np.concatenate([e for _, e in chunks])
    eeg = np.random.default_rng(31).normal(size=(len(meta), 9))
    states = np.column_stack((meta[:, 0], elapsed, meta[:, 5:5+task_m]))
    state_columns = ["true_label", "cue_elapsed_sec", *[f"intensity_{c+1}" for c in range(task_m)]]
    stream, bank = EpochStream(cfg), EdgeModelBank(cfg)
    epochs = []
    for a in range(0, len(eeg), 256):
        epochs.extend(stream.feed(eeg[a:a+256], meta[a:a+256]))
    for e in epochs:
        if e.training:
            bank.collect(e)
    assert bank.ready(), bank.counts
    models = fit_all_methods(bank)
    predictions = []
    for e in epochs:
        if not e.online:
            continue
        test = tests[e.test_id-1]
        pred, scores = models[test["method"]].predict(e.edge, e.x)
        publication = origin+e.stop/fs+.001
        published = publication <= test["online_end"]
        predictions.append(dict(edge=e.edge+1, edge_sample=e.edge_sample, start=e.start, stop=e.stop,
            publication_time=publication if published else None, prediction=pred+1,
            scores=scores.tolist(), lag_seconds=.001, test_id=e.test_id,
            method=test["method"], stimulus_id=e.stimulus_id,
            status="published" if published else "skipped_stale_or_ended"))
    for test in tests:
        cues = [(e["time"], e["cue"]) for e in events if e["test_id"] == test["test_id"]]
        preds = [(p["publication_time"], p["prediction"]) for p in predictions
                 if p["test_id"] == test["test_id"] and p["publication_time"] is not None]
        test.update(time_accuracy(cues, preds, test["online_start"], test["online_end"], cued))
        test["prediction_count"] = len(preds)
    write_json(root/"config.json", cfg.to_dict())
    write_json(root/"summary.json", dict(config=cfg.to_dict(), completed=True, error=None,
                                         model_frozen=True, simulated=True, tests=tests))
    write_json(root/"training.json", dict(counts=bank.counts.tolist(), frozen=True,
        index_columns=["edge_zero_based", "class_zero_based", "segment", "edge_sample", "start", "stop"], windows=bank.training_index))
    write_json(root/"events.json", events)
    write_json(root/"predictions.json", predictions)
    write_csv(root/"decoder_batches.csv", [dict(start=0, stop=len(eeg))])
    write_csv(root/"batches.csv", [dict(drop_events=0)])
    np.savez(root/"recording.npz", eeg=eeg, states=states, metadata=meta,
             fs=cfg.fs, metadata_columns=metadata_columns(task_m), state_columns=state_columns)
    joblib.dump(dict(config=cfg.to_dict(), models=models), root/"frozen_model.joblib")
    return models


class ValidationTests(unittest.TestCase):
    def test_uncued_run_keeps_replay_without_accuracy(self):
        with temporary_run() as root, threadpool_limits(limits=1):
            make_run(root, cued=False)
            with contextlib.redirect_stdout(io.StringIO()):
                report = validate_run(root, root/"audit")
            self.assertEqual(report["status"], "pass_with_warnings", report["checks"])
            self.assertTrue(all(t["time_accuracy"] is None for t in report["performance"]))
            self.assertEqual((root/"audit"/"switch_events.csv").read_text(encoding="utf-8-sig").count("\n"), 1)

    def test_known_timeline_and_mask(self):
        # Correct: [.5,1) and [1.4,3) = 2.1 s. Mask [1,1.6) removes .2 correct seconds.
        result = independent_accuracy([(0, 1), (1, 2)], [(.5, 1), (1.4, 2)], 0, 3)
        self.assertAlmostEqual(result["time_accuracy"], .7)
        masked = result["switch_excluded_600ms"]
        self.assertAlmostEqual(masked["correct_seconds"], 1.9)
        self.assertAlmostEqual(masked["duration_seconds"], 2.4)
        self.assertEqual(masked["switch_count"], 1)

    def test_mask_overlap_first_cue_and_uncued(self):
        result = independent_accuracy([(0, 1), (.2, 1), (1, 2), (1.2, 1)], [], 0, 1.5)
        self.assertAlmostEqual(result["switch_excluded_600ms"]["excluded_seconds"], .5)
        self.assertEqual(result["switch_excluded_600ms"]["switch_count"], 2)
        self.assertIsNone(independent_accuracy([], [], 0, 3, False)["time_accuracy"])

    def test_recovery_and_unrecovered(self):
        cues = [(0, 1), (1, 2), (2, 1)]
        preds = [(0, 1), (1.1, 2), (1.15, 1), (1.4, 2)]
        rows, curve = switch_analysis(cues, preds, 0, 3, [-.1, 0, .5], .2)
        self.assertAlmostEqual(rows[0]["recovery_onset_seconds"], .4)
        self.assertAlmostEqual(rows[0]["recovery_confirmed_seconds"], .6)
        self.assertFalse(rows[1]["recovered"])
        self.assertIsNone(rows[1]["recovery_onset_seconds"])
        self.assertEqual(curve[1]["accuracy"], 0.)

    def test_end_to_end_and_corruption(self):
        with temporary_run() as temp, threadpool_limits(limits=1):
            root = Path(temp)
            self.assertEqual(root.resolve().parent, Path(__file__).resolve().parent)
            models = make_run(root)
            with contextlib.redirect_stdout(io.StringIO()):
                good = validate_run(root, root/"good")
            failures = [c for c in good["checks"] if c["status"] == "fail"]
            self.assertEqual(good["status"], "pass_with_warnings", failures)
            predictions = read_json(root/"predictions.json")
            predictions[0]["scores"][0] += 10
            predictions[1]["start"] += 2
            write_json(root/"predictions.json", predictions)
            summary = read_json(root/"summary.json")
            summary["tests"][0]["time_accuracy"] += .1
            write_json(root/"summary.json", summary)
            training = read_json(root/"training.json")
            training["windows"][0][1] = 1-training["windows"][0][1]
            write_json(root/"training.json", training)
            models["Aug_FB_TRCA"].banks[0][0][0].templates[0, 0, 0] += 10
            cfg = read_json(root/"config.json")
            joblib.dump(dict(config=cfg, models=models), root/"frozen_model.joblib")
            with contextlib.redirect_stdout(io.StringIO()):
                bad = validate_run(root, root/"bad")
            names = {c["name"] for c in bad["checks"] if c["status"] == "fail"}
            self.assertTrue({"frozen_prediction_replay", "training_index_reconstruction", "trca_template_mean",
                             "prediction_window_mapping", "summary_metrics"} <= names, names)

    def test_multiclass_600hz_legacy_summary_and_skip_refit(self):
        with temporary_run() as temp, threadpool_limits(limits=1):
            root = Path(temp)
            self.assertEqual(root.resolve().parent, Path(__file__).resolve().parent)
            make_run(root, task_m=4, refresh_rate=600)
            summary = read_json(root/"summary.json")
            for test in summary["tests"]:
                test.pop("switch_excluded_600ms", None)
            write_json(root/"summary.json", summary)
            with contextlib.redirect_stdout(io.StringIO()):
                report = validate_run(root, root/"audit")
                quick = validate_run(root, root/"quick", refit=False)
            self.assertEqual(report["lda_feature_rate_hz"], 1000.)
            self.assertEqual(report["status"], "pass_with_warnings", report["checks"])
            self.assertEqual(quick["status"], "incomplete")


if __name__ == "__main__":
    unittest.main()
