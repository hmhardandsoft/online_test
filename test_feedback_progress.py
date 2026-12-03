import unittest
import csv
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from feedback_progress import FeedbackProgress, PredictionEvents, draw_cue_progress


def spec(segment=1, target=1, duration=4., **extra):
    return dict(test_id=1, stimulus_id=1, segment=segment, target=target,
                planned_seconds=duration, **extra)


class ProgressTests(unittest.TestCase):
    def test_variable_publications_and_hold(self):
        f = FeedbackProgress()
        f.presentation(10., spec())
        f.consume([[10.2, 1, 1, 1, 1], [10.3, 2, 1, 1, 2], [10.9, 1, 1, 1, 3]], 11.)
        self.assertAlmostEqual(f.view(1, 1)['ratio'], .2/4)
        f.consume([], 11.5)
        self.assertAlmostEqual(f.view(1, 1)['ratio'], .7/4)
        f.consume([], 11.5)
        self.assertAlmostEqual(f.view(1, 1)['ratio'], .7/4)

    def test_actual_swap_boundary_and_previous_label(self):
        f = FeedbackProgress()
        f.presentation(10., spec(duration=2.))
        f.consume([[10., 1, 1, 1, 1]], 11.9)
        f.presentation(12., spec(segment=2, target=2, duration=2.))
        f.consume([[12.2, 2, 1, 1, 2]], 13.)
        self.assertAlmostEqual(f.segments[0]['correct_seconds'], 2.)
        self.assertAlmostEqual(f.view(1, 2)['ratio'], .8/2)

    def test_deadline_and_no_fill_after_budget(self):
        f = FeedbackProgress()
        f.presentation(10., spec(test_deadline=11.2))
        f.consume([[10.3, 1, 1, 1, 1]], 12.)
        self.assertAlmostEqual(f.view(1, 1)['budget_seconds'], 1.2)
        self.assertAlmostEqual(f.view(1, 1)['ratio'], .9/1.2)

    def test_abort_does_not_rescale(self):
        f = FeedbackProgress()
        f.presentation(10., spec())
        f.presentation(12., None)
        f.consume([[10.5, 1, 1, 1, 1]], 13.)
        s = f.segments[0]
        self.assertEqual(s['budget_seconds'], 4.)
        self.assertEqual(s['correct_seconds'], 1.5)
        self.assertFalse(s['completed_budget'])

    def test_no_prediction_wrong_prediction_and_new_test(self):
        f = FeedbackProgress()
        f.presentation(10., spec())
        f.consume([[11., 2, 1, 1, 1]], 14.)
        self.assertEqual(f.view(1, 1)['ratio'], 0.)
        s = spec(segment=2); s.update(test_id=2, stimulus_id=2, target=2)
        f.presentation(15., s)
        f.consume([], 16.)
        self.assertEqual(f.view(2, 2)['ratio'], 0.)

    def test_overflow_is_explicit_and_invalid(self):
        ring = PredictionEvents(capacity=2)
        for i in range(3):
            ring.append(10.+i, 1, 1, 1, i+1)
        rows, cursor, lost = ring.read_since(0)
        self.assertEqual((cursor, lost), (3, 1))
        self.assertEqual(len(rows), 2)
        self.assertEqual(ring.read_since(cursor)[0], [])
        f = FeedbackProgress(); f.presentation(10., spec())
        f.consume(rows, 13., lost)
        self.assertFalse(f.view(1, 1)['valid'])
        self.assertEqual(f.invalid_reason, 'prediction_event_overflow')

    def test_fixed_outline_geometry(self):
        quads, colors = [], []
        stim = SimpleNamespace(positions=[(0, 0)], square_side=100.,
                               _draw_quad=lambda *v: quads.append(v))
        graphics = SimpleNamespace(glColor3f=lambda *c: colors.append(c))
        draw_cue_progress(stim, graphics, 1, 0.)
        outline, background = quads
        quads.clear()
        draw_cue_progress(stim, graphics, 1, .5)
        self.assertEqual(quads[:2], [outline, background])
        self.assertAlmostEqual(quads[2][2]-quads[2][0], (background[2]-background[0])/2)
        self.assertGreater(quads[2][0], outline[0])
        self.assertEqual(colors[-3], (1., 0., 0.))  # Fixed outline.
        self.assertEqual(colors[-1], colors[-3])  # Fill is the same red.
        self.assertAlmostEqual(-stim.square_side/2-outline[3], .12*stim.square_side)

    def test_render_follows_cue_not_prediction_and_has_no_arrow(self):
        from online_experiment import draw_frame
        from online_core import ONLINE, TRAIN
        quads = []
        stim = SimpleNamespace(positions=[(0., 0.), (300., 0.)], square_side=100.,
            _draw_quad=lambda *v: quads.append(v), _draw_target_square=lambda *a: None)
        # Deliberately no glBegin/glVertex APIs: a triangle call fails this test.
        graphics = SimpleNamespace(GL_COLOR_BUFFER_BIT=1, glClear=lambda *a: None,
            glLoadIdentity=lambda: None, glFlush=lambda: None, glColor3f=lambda *a: None)
        cfg = SimpleNamespace(feedback=True, online_mode='cued')
        draw_frame(stim, graphics, cfg, ONLINE, 1, 2, [1., 0.], feedback_ratio=.5)
        self.assertEqual(len(quads), 3)
        self.assertEqual(quads[0][0], -50.)  # Cue 1, not predicted target 2.
        quads.clear()
        draw_frame(stim, graphics, cfg, TRAIN, 1, 2, [1., 0.], feedback_ratio=.5)
        self.assertEqual(len(quads), 2)  # No scored fill during training.
        quads.clear()
        cfg.online_mode = 'uncued'
        draw_frame(stim, graphics, cfg, ONLINE, 0, 2, [1., 0.], feedback_ratio=.5)
        self.assertEqual(quads, [])

    def test_saved_log_auditor_detects_mismatch_and_incomplete_stream(self):
        from verify_feedback_run import verify
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            segment = dict(test_id=1, stimulus_id=1, segment=1, target=1,
                start=10., budget_end=12., actual_end=12., budget_seconds=2.,
                correct_seconds=1., valid=True)
            (run/'feedback_segments.json').write_text(json.dumps([segment]), encoding='utf-8')
            (run/'predictions.json').write_text(json.dumps([
                dict(publication_time=10.5, prediction=1, test_id=1, stimulus_id=1),
                dict(publication_time=11.5, prediction=2, test_id=1, stimulus_id=1)
            ]), encoding='utf-8')
            frame = dict(frame=1, feedback_segment_id=1, feedback_valid=1, test_id=1,
                         feedback_asof_time=11., feedback_ratio=.25)
            def save_frame():
                with (run/'frames.csv').open('w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=frame)
                    writer.writeheader(); writer.writerow(frame)
            save_frame()
            self.assertTrue(verify(run)['passed'])
            frame['feedback_ratio'] = .5
            save_frame()
            self.assertEqual(verify(run)['frame_mismatches'], [1])
            frame['feedback_valid'] = 0
            save_frame()
            self.assertFalse(verify(run)['verification_complete'])
            segment['valid'] = False
            (run/'feedback_segments.json').write_text(json.dumps([segment]), encoding='utf-8')
            self.assertEqual(verify(run)['invalid_segments'], 1)


if __name__ == '__main__':
    unittest.main()
