import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'tools/visualization'))
from summarize_reality import summarize


class ReplayStats(unittest.TestCase):
    def test_weight_by_matching_samples_and_keep_missing_frames(self):
        log = """
[GaussianHead] frame=0 predicted=2
[OnlineRadiance] frame=0 matched=0 adapted=0 base_l1=0 online_l1=0
[GaussianHead] frame=1 predicted=2
[OnlineRadiance] frame=1 matched=1 adapted=2 base_l1=3 online_l1=3
[GaussianHead] frame=2 predicted=3
[OnlineRadiance] frame=2 matched=3 adapted=3 base_l1=9 online_l1=3
[ReplayLatency] frame=1 total_ms=123.50
[FreeView] maps=3 map_hz=10 rendered=4 render_hz=25 interpolated=1 missed=2
"""
        result = summarize(log)
        self.assertEqual(result['radiance']['online_rgb_mae'], 1.5)
        self.assertEqual(result['radiance']['change_pct'], -50.)
        self.assertEqual(result['display']['unobserved_inputs'], 2)
        self.assertEqual(result['display']['p95_ms'], 123.5)

    def test_v6_depth_stages_count_display_samples_and_keep_sky(self):
        report = summarize("""
[GaussianHead] frame=0 predicted=2
[SurfaceResolve] frame=0 missing=100 reprojected=1 bracketed=10 sky=80
[SurfaceResolve] frame=0 missing=10 reprojected=105 bracketed=5 sky=7
[SurfaceResolve] frame=0 missing=8 reprojected=3 bracketed=82 sky=1
""")
        self.assertEqual(report['inputs'], 1)
        depth = report['SurfaceResolve']
        self.assertEqual(depth['samples'], 3)
        self.assertEqual(depth['missing_before_reprojection'], 324)
        self.assertEqual(depth['missing_after_reprojection'], 215)
        self.assertEqual(depth['missing_after_interpolation'], 118)
        self.assertEqual(depth['sky'], 88)
        self.assertEqual(depth['per_render_mean']['missing_before_reprojection'], 108.)
        # The median of the sums differs from the sum of the medians.
        self.assertEqual(depth['per_render_median']['missing_before_reprojection'], 111)
        self.assertEqual(depth['per_render_median']['missing'], 10)

    def test_v5_color_only_counts_do_not_confer_depth(self):
        depth = summarize("""
[GaussianHead] frame=0 predicted=2
[Disocclusion] missing=50 verified=22 paired=15 extended=2
[Disocclusion] missing=60 verified=13 paired=10 extended=1
""")['Disocclusion']
        self.assertEqual(depth['missing'], 110)
        self.assertEqual(depth['verified'], 35)
        self.assertEqual(depth['per_render_mean']['missing'], 55)
        self.assertNotIn('missing_after_interpolation', depth)

    def test_cuda_counter_memory_gauge_and_joint_training(self):
        report = summarize("""
[ObservedDepth] frame=0 cuda_grids=6
[GaussianHead] frame=0 predicted=15
[SceneMemory] frame=0 retained=12 fused=0 restored=0
[JointHead] frame=0 depth_pairs=0 tightened=0 anchors=10
[OnlineRadiance] frame=0 matched=0 adapted=0 base_l1=0 online_l1=0
[ObservedDepth] frame=1 cuda_grids=11
[GaussianHead] frame=1 predicted=14
[SceneMemory] frame=1 retained=8 fused=7 restored=2
[JointHead] frame=1 depth_pairs=2 tightened=5 anchors=6
[OnlineRadiance] frame=1 matched=5 adapted=10 base_l1=15 online_l1=10
""")
        self.assertEqual(report['ObservedDepth']['cuda_grids'], 11)
        cache = report['SceneMemory']
        self.assertEqual(cache['retained_peak'], 12)
        self.assertEqual(cache['retained_final'], 8)
        self.assertEqual(cache['retained_mean'], 10)
        self.assertEqual(cache['fused'], 7)
        self.assertEqual(cache['restored'], 2)
        self.assertEqual(report['JointHead']['depth_pairs'], 2)
        self.assertEqual(report['JointHead']['tightened'], 5)
        self.assertEqual(report['JointHead']['anchors'], 16)
        self.assertEqual(report['radiance']['online_rgb_mae'], 2.)

    def test_v6_counter_reset_or_truncated_input_is_rejected(self):
        heads = '[GaussianHead] frame=0\n[GaussianHead] frame=1\n'
        with self.assertRaisesRegex(ValueError, 'counter'):
            summarize(heads + '[ObservedDepth] frame=0 cuda_grids=6\n'
                      '[ObservedDepth] frame=1 cuda_grids=3')
        with self.assertRaisesRegex(ValueError, 'JointHead'):
            summarize(heads + '[JointHead] frame=0 depth_pairs=0 tightened=0 anchors=3')
        with self.assertRaisesRegex(ValueError, 'SurfaceResolve'):
            summarize(heads + '[SurfaceResolve] frame=0 missing=4')

    def test_no_correspondence_has_no_score(self):
        report = summarize('[GaussianHead] frame=0 predicted=0\n'
                           '[OnlineRadiance] frame=0 matched=0 adapted=0 base_l1=0 online_l1=0')
        self.assertIsNone(report['radiance']['change_pct'])
        self.assertNotIn('display', report)

    def test_incomplete_or_mixed_replay(self):
        with self.assertRaises(ValueError):
            summarize('[GaussianHead] frame=0\n[ReplayLatency] frame=0 total_ms=12')
        with self.assertRaises(ValueError):
            summarize('[GaussianHead] frame=1\n[OnlineRadiance] frame=0')


if __name__ == '__main__':
    unittest.main()
