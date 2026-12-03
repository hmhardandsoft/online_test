"""Shared tests: identities, timing definitions, stage boundaries and legacy logs."""
import copy
import unittest

from pipeline_diagnostics import summarize


class PipelineTimingTests(unittest.TestCase):
    def setUp(self):
        self.summary = dict(config=dict(fs=2000, refresh_rate=120, feedback=True),
            stage_codes={'1': 'training', '5': 'online'}, tests=[dict(
                test_id=1, method='Aug_FB_LDA', online_start=10., online_end=11.)])
        self.batches = [dict(batch_id=i, stage=5, test_id=1, start_sample=i*10,
            stop_sample=(i+1)*10, get_return=10.+i*.005, snapshot_before=10.+i*.005,
            snapshot_after=10.+i*.005+.0001, publish_time=10.+i*.005+.0002,
            drop_events=0) for i in range(3)]
        self.decoder = [dict(decoder_batch_id=0, stage=5, test_id=1, start=0, stop=20,
            processing_start=10.006, epochs_ready=10.007, processing_end=10.008,
            processing_seconds=.002, backlog_samples=10)]
        # Identical labels are distinct publications. Second result is never displayed.
        self.predictions = [dict(prediction_id=i+1, decoder_batch_id=0, test_id=1,
            start=0, stop=20, prediction=2, publication_time=t, lag_seconds=.005,
            classification_start=t-.002, classification_end=t-.001)
            for i, t in enumerate([10.01, 10.02, 10.03])]
        self.frames = [dict(stage='online', test_id=1, read_prediction_id=pid,
            read_prediction_time=t, prediction_read_end=swap-.001, swap_after=swap,
            displayed_prediction=2 if pid else 0, feedback_enabled=1)
            for pid, t, swap in [(0, None, 10.001), (1, 10.01, 10.015), (3, 10.03, 10.035)]]

    def report(self):
        return summarize(self.summary, self.batches, self.decoder, self.predictions, self.frames)

    def test_same_label_keeps_distinct_publications_and_display_join(self):
        t = self.report()['tests'][0]
        self.assertEqual(t['published_count'], 3)
        self.assertEqual(t['publications_used_in_feedback'], 2)
        self.assertEqual(t['publications_not_used_in_feedback'], 1)
        self.assertAlmostEqual(t['publication_gap_seconds']['p50'], .01)
        self.assertAlmostEqual(t['first_display_wait_seconds']['p50'], .005)
        self.assertAlmostEqual(t['output_age_at_read_seconds']['p50'], .004)
        self.assertAlmostEqual(t['tail_without_new_publication_seconds'], .97)

    def test_end_exclusive_sample_lookup_and_processing_metrics(self):
        r = self.report()
        self.assertAlmostEqual(r['tests'][0]['window_batch_return_to_classification_seconds']['p50'], .013)
        d = r['decoding']['stages']['online']
        self.assertAlmostEqual(d['batch_to_decoder_start_seconds']['p50'], .001)
        self.assertAlmostEqual(d['backlog_seconds']['p50'], .005)
        self.assertAlmostEqual(d['filtering_and_epoch_build_seconds']['p50'], .001)

    def test_stage_and_test_boundaries_do_not_count_as_batch_jitter(self):
        self.batches[0]['stage'] = 1
        self.batches[0]['get_return'] = 1.
        r = self.report()
        self.assertEqual(r['acquisition']['stages']['training']['batch_interval_seconds']['count'], 0)
        self.assertAlmostEqual(r['acquisition']['stages']['online']['batch_interval_seconds']['maximum'], .005)
        self.batches[2]['test_id'] = 2
        self.assertEqual(self.report()['acquisition']['stages']['online']['batch_interval_seconds']['count'], 0)

    def test_no_publications_is_not_zero_age(self):
        self.predictions = []
        self.frames = self.frames[:1]
        t = self.report()['tests'][0]
        self.assertEqual(t['no_publications_duration_seconds'], 1.)
        self.assertIsNone(t['output_age_at_read_seconds']['p50'])
        self.assertIsNone(t['first_publication_wait_seconds'])

    def test_legacy_does_not_infer_identity_from_label(self):
        for p in self.predictions:
            del p['prediction_id']
            del p['classification_start']
            del p['classification_end']
        for f in self.frames:
            del f['read_prediction_id']
        r = self.report()
        self.assertIsNone(r['tests'][0]['publications_used_in_feedback'])
        self.assertEqual(r['tests'][0]['classification_seconds']['count'], 0)
        self.assertTrue(r['observations'])

    def test_cross_test_identity_is_reported(self):
        self.frames[1]['test_id'] = 2
        self.assertEqual(self.report()['association']['frame_reference_mismatches'], 1)

    def test_progress_feedback_does_not_claim_prediction_label_display(self):
        self.summary['feedback_mode'] = 'cue_progress_v1'
        for f in self.frames:
            f['feedback_mode'] = 'cue_progress_v1'
            f['displayed_prediction'] = 0
        r = self.report()
        self.assertEqual(r['association']['frame_reference_mismatches'], 0)
        t = r['tests'][0]
        self.assertIsNone(t['publications_used_in_feedback'])
        self.assertIsNone(t['publications_not_used_in_feedback'])
        self.assertEqual(t['first_display_wait_seconds']['count'], 0)
        self.assertAlmostEqual(t['output_age_at_read_seconds']['p50'], .004)
        self.frames[1]['test_id'] = 2
        self.assertEqual(self.report()['association']['frame_reference_mismatches'], 1)

    def test_feedback_disabled_and_inputs_unchanged(self):
        self.summary['config']['feedback'] = False
        for f in self.frames:
            f['feedback_enabled'] = 0
            f['displayed_prediction'] = 0
        before = copy.deepcopy((self.summary, self.batches, self.decoder, self.predictions, self.frames))
        r = self.report()
        self.assertEqual(r['tests'][0]['publications_used_in_feedback'], 0)
        self.assertEqual(r['association']['frame_reference_mismatches'], 0)
        self.assertEqual(before, (self.summary, self.batches, self.decoder, self.predictions, self.frames))


if __name__ == '__main__':
    unittest.main()
