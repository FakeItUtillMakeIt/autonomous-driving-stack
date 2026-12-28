import json
from pathlib import Path
import tempfile
import unittest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"tools/visualization"))
try:
    import numpy as np
    import cv2
except ImportError:
    if __name__ == "__main__":
        sys.exit(77)
    raise unittest.SkipTest("Requires NumPy and OpenCV")

from compare_surface import SHAPE, evaluate, groups, register, shared_views, summarize, zbuffer


class SurfaceQuality(unittest.TestCase):
    def test_two_poses_and_nearest_return(self):
        pair = np.tile(np.eye(4)[:3], (2, 1, 1))
        pair[0, 0, 3] = 7.
        pair[1, 0, 3] = 5.
        pair[1, :2, :2] = [[0, -1], [1, 0]]
        xyz = np.array([[2., -3., 4.], [2., -3., 6.]])
        registered = register(xyz, pair[1], pair[0])
        np.testing.assert_allclose(registered[:, :2], [[1, 2], [1, 2]])
        buf = zbuffer(registered, np.eye(4)[:3])
        self.assertEqual(buf[0, 0], 4.)
        self.assertEqual(np.isfinite(buf).sum(), 1)

    def test_shared_visibility_rejects_occlusions_and_compares_point_ids(self):
        first = np.array([[40., 0., 0., 0.], [0., 40., 0., 0.], [0., 0., 1., 0.]])
        second = first.copy()
        second[0, 3] = -80.
        # In camera A the points occupy three cells. In B, the second point
        # lands on the first point but is hidden by its smaller optical Z.
        points = np.array([[3., 1., 5.], [4., 2., 10.], [6., 1., 5.]])
        (z0, m0), (z1, m1) = shared_views(points, [first, second])
        self.assertEqual(np.isfinite(z0).sum(), 3)
        self.assertEqual(np.isfinite(z1).sum(), 2)
        self.assertEqual(z0[2, 4], 10.)
        self.assertFalse(m0[2, 4])
        self.assertEqual(z1[2, 2], 5.)
        self.assertTrue(m0[2, 6] and m1[2, 2])
        self.assertEqual(m0.sum(), 2)
        self.assertEqual(m1.sum(), 2)
        np.testing.assert_array_equal(z0, zbuffer(points, first))

    def test_overlap_requires_two_in_range_views_and_keeps_closer_occluders(self):
        first = np.array([[40., 0., 0., 0.], [0., 40., 0., 0.], [0., 0., 1., 0.]])
        second = first.copy()
        second[0, 3] = -80.
        points = np.array([[2.4, .4, 2.], [4., 2., 10.], [1., 1., 5.]])
        # The below-range point hides the 10 m return in B. The third
        # return is outside B. Neither is a valid overlap.
        for _, overlap in shared_views(points, [first, second]):
            self.assertFalse(overlap.any())
        for _, overlap in shared_views(np.empty((0, 3)), [first, second]):
            self.assertFalse(overlap.any())

    def test_no_reward_for_hiding_outliers(self):
        result = summarize([np.array([[4., 4., 4.], [7., 7.4, 0.], [10., 11., np.nan]])])
        self.assertEqual(result["common"], 1)
        self.assertEqual(result["baseline_only"], 2)
        self.assertEqual(result["candidate"]["common_mae_m"], 0)
        self.assertGreater(result["change_pct"]["capped_mae_including_missing_m"], 0.)

    def test_edge_and_smooth(self):
        future = np.full((12, 12), np.inf, np.float32)
        future[5, 2:5] = [5., 5., 10.]
        future[8, 7:10] = [6., 6., 6.]
        current = np.full_like(future, np.inf)
        current[5, 3] = 5.
        masks = groups(future, current)
        self.assertEqual(masks["edge"].sum(), 3)
        self.assertEqual(masks["edge_no_current_hit"].sum(), 2)
        self.assertEqual(masks["smooth"].sum(), 3)
        self.assertEqual(masks["no_current_hit"].sum(), 5)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a, b, pc = root/'baseline', root/'candidate', root/'pointcloud'
            for path in (a, b, pc):
                path.mkdir()
            names = list('abcdef')
            projection = np.eye(4)[:3].reshape(-1).tolist()
            cams = [dict(name=c, projection=projection, timestamp=0) for c in names]
            frames = [dict(frame_id=i, lidar_timestamp=i, cameras=cams) for i in range(2)]
            (root/'cameras.json').write_text(json.dumps(dict(camera_order=names, frames=frames)))
            np.savetxt(root/'poses.csv', [[i]+projection for i in range(2)])
            np.array([[1.,1.,6.,0.]], '<f4').tofile(pc/'000000.bin')
            np.array([[1.,1.,7.,0.]], '<f4').tofile(pc/'000001.bin')
            np.full(SHAPE, 6., '<f4').tofile(a/'000000.bin')
            np.full(SHAPE, 7., '<f4').tofile(b/'000000.bin')
            scores = evaluate(root, a, b, 4)
            self.assertEqual(scores["groups"]["all"]["common"], 6)
            self.assertEqual(scores["groups"]["overlap"], scores["groups"]["all"])
            self.assertEqual(scores["groups"]["overlap_no_current_hit"]["targets"], 0)
            self.assertEqual(scores["groups"]["overlap_edge"]["targets"], 0)
            self.assertEqual(scores["groups"]["all"]["change_pct"]["common_mae_m"], -100)
            self.assertEqual(scores["groups"]["no_current_hit"]["targets"], 0)
            json.dumps(scores, allow_nan=False)
            # An asynchronous camera is later than the next scan at frame 1.
            frames[1]["cameras"] = [dict(c, timestamp=3) for c in cams]
            frames.append(dict(frame_id=2, lidar_timestamp=2, cameras=cams))
            manifest = root/'cameras.json'
            manifest.write_text(json.dumps(dict(camera_order=names, frames=frames)))
            np.savetxt(root/'poses.csv', [[i]+projection for i in range(3)])
            filtered = evaluate(root, a, b, 1)
            self.assertEqual(filtered["source_frames"], [0])
            self.assertEqual(filtered["skipped_nonfuture"][0]["frame_id"], 1)
            self.assertEqual(filtered["groups"], scores["groups"])
            frames[0]["cameras"][0]["timestamp"] = 1
            manifest.write_text(json.dumps(dict(camera_order=names, frames=frames)))
            with self.assertRaisesRegex(ValueError, "No target scans"):
                evaluate(root, a, b, 1)


if __name__ == "__main__":
    unittest.main()
