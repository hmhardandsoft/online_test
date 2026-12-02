"""Scoring contract: publication-time hold with a union of switch masks."""
import unittest
from online_core import time_accuracy


class SwitchAccuracyTests(unittest.TestCase):
    def check(self, cues, predictions, start, stop, expected):
        result = time_accuracy(cues, predictions, start, stop)
        metric = result['switch_excluded_1s']
        self.assertEqual(metric['exclusion_seconds'], 1.0)
        for key, value in expected.items():
            if value is None:
                self.assertIsNone(metric[key])
            else:
                self.assertAlmostEqual(metric[key], value, places=10, msg=key)
        self.assertAlmostEqual(result['duration_seconds'], metric['duration_seconds']+metric['excluded_seconds'])
        if result['correct_seconds'] is not None:
            self.assertAlmostEqual(result['correct_seconds'], metric['correct_seconds']+metric['excluded_correct_seconds'])
        return result

    def test_subtract_only_correct_part_and_keep_publications_during_mask(self):
        r=self.check([(0,1),(2,2)],[(0,1),(2.2,2)],0,4,
                     dict(duration_seconds=3,correct_seconds=3,excluded_seconds=1,
                          excluded_correct_seconds=.8,time_accuracy=1,switch_count=1))
        self.assertAlmostEqual(r['time_accuracy'],.95)

    def test_first_cue_and_repeated_label_not_switches_missing_output_counts(self):
        self.check([(0,1),(.1,1),(2,1)],[(1,1)],0,4,
                   dict(duration_seconds=4,correct_seconds=3,time_accuracy=.75,switch_count=0))

    def test_overlapping_masks_union_and_partial_final_segment(self):
        self.check([(0,1),(1,2),(1.3,3),(2.8,2)],[(0,1)],0,3,
                   dict(duration_seconds=1.5,correct_seconds=1,excluded_seconds=1.5,
                        excluded_correct_seconds=0,time_accuracy=1/1.5,switch_count=3))

    def test_prediction_changes_at_mask_boundary_and_within_mask(self):
        self.check([(0,1),(1,2)],[(0,1),(1.1,2),(2,1),(2.2,2)],0,3,
                   dict(duration_seconds=2,correct_seconds=1.8,
                        excluded_correct_seconds=.9,time_accuracy=.9))

    def test_real_switch_at_start_can_exclude_entire_interval(self):
        self.check([(-1,1),(0,2)],[(0,2)],0,.5,
                   dict(duration_seconds=0,correct_seconds=0,excluded_seconds=.5,
                        excluded_correct_seconds=.5,time_accuracy=None,switch_count=1))

    def test_prior_history_and_other_test_do_not_create_mask(self):
        self.check([(-2,1),(-.1,2),(1,1)], [(-.5,2)],0,1,
                   dict(duration_seconds=1,correct_seconds=1,time_accuracy=1,switch_count=0))
        self.check([(10,2)],[(10,2)],10,11,
                   dict(duration_seconds=1,correct_seconds=1,time_accuracy=1,switch_count=0))

    def test_uncued_and_empty_test_have_no_accuracy(self):
        for start,stop,cued in [(0,2,False),(1,1,True),(2,1,True)]:
            r=time_accuracy([],[],start,stop,cued)
            self.assertIsNone(r['time_accuracy'])
            self.assertIsNone(r['switch_excluded_1s']['time_accuracy'])

    def test_all_incorrect_after_switch_is_not_removed_after_mask_end(self):
        self.check([(0,1),(1,2)],[(0,1)],0,3,
                   dict(duration_seconds=2,correct_seconds=1,time_accuracy=.5))


if __name__=='__main__':
    unittest.main()
