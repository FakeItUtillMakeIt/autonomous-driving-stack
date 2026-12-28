import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'tools/visualization'))
try:
    import cv2
    import numpy as np
except ImportError:
    if __name__ == '__main__':
        sys.exit(77)
    raise unittest.SkipTest('Requires NumPy and OpenCV')

from validate_views import H, N, SHAPE, W, capture, edge_residual, pairs, reproject, roundtrip, score, validate


class HeldOutViews(unittest.TestCase):
    def test_roundtrip_with_sensor_offset_is_read_only(self):
        projection = np.array([[50., 0., 18., -100.], [0., 50., 12., 0.], [0., 0., 1., 0.]])
        frame = {'lidar_translation': [5., 1., 0.]}
        rays = np.column_stack([np.linalg.inv(projection[:, :3]), [7., 1., 0.]])
        camera = dict(projection=projection, pixel_depth_to_lidar_ego=rays)
        self.assertLess(roundtrip(frame, camera), 1e-10)
        np.testing.assert_array_equal(rays[:, 3], [7., 1., 0.])
        rays[0, 3] += .3
        self.assertAlmostEqual(roundtrip(frame, camera), 5.)
        projection[2, 2] = 2
        with self.assertRaisesRegex(ValueError, 'metric'):
            roundtrip(frame, camera)
        projection[2, 2] = 0
        with self.assertRaisesRegex(ValueError, 'singular'):
            roundtrip(frame, camera)

    def test_targets_must_be_strictly_future_across_all_sensors(self):
        times = np.repeat(np.arange(5)[:, None]*100, N+1, axis=1)
        times[0, 4] = 50
        times[1, 3] = 50  # target camera coincides with another source camera
        times[2, 0] = 90  # target LiDAR precedes a source exposure
        selected, excluded = pairs(times, {3}, 1)
        self.assertEqual(selected, [3])
        self.assertTrue(excluded[0]['next_rgb_nonfuture'])
        self.assertTrue(excluded[1]['next_lidar_nonfuture'])
        self.assertTrue(excluded[2]['next_image_reused'])
        with self.assertRaisesRegex(ValueError, 'Stride'):
            pairs(times, set(), 0)

    def test_reprojection_translates_and_keeps_nearest_surface(self):
        p = np.diag([40., 40., 1., 1.])[:3]
        src = dict(projection=p)
        pose = np.eye(4)[:3]
        nxt = pose.copy()
        nxt[0, 3] = 1.
        # One metre baseline moves the near point two cells and the far
        # point one cell. Both land at column 2. Invalid values are ignored.
        z = np.zeros((H, W), np.float32)
        z[2, 2:7] = [np.nan, 10., 5., 40., -1.]
        c = np.zeros((H, W, 3), np.uint8)
        c[2, 3] = [100, 0, 0]
        c[2, 4] = [0, 0, 180]
        depth, rgb = reproject(src, src, pose, nxt, z, c)
        self.assertEqual(np.isfinite(depth).sum(), 1)
        self.assertEqual(depth[2, 2], 5)
        np.testing.assert_array_equal(rgb[2, 2], [0, 0, 180])
        translated = p.copy()
        translated[0, 3] = -40
        z2, rgb2 = reproject(src, dict(projection=translated), pose, pose, z, c)
        np.testing.assert_array_equal(depth, z2)
        np.testing.assert_array_equal(rgb, rgb2)

    def test_depth_gate_and_fixed_population_penalty(self):
        truth = np.full(4, 5., np.float32)
        rgb = np.full((4, 3), 128, np.uint8)
        base = (truth.copy(), np.full_like(rgb, 120))
        candidate = (np.array([5., 3., 7., np.inf]), rgb)
        data = score(truth, rgb, [base, candidate])
        self.assertEqual(data['common_depth_consistent'], 1)
        self.assertEqual(data['candidate']['coverage_pct'], 75)
        for key in ('consistent_pct', 'in_front_pct', 'behind_pct'):
            self.assertEqual(data['candidate'][key], 25)
        self.assertEqual(data['candidate']['shared_mae_rgb255'], 0.)
        self.assertIsNone(data['candidate']['shared_psnr_db'])
        self.assertAlmostEqual(data['baseline']['shared_psnr_db'], 20*np.log10(255./8))
        self.assertEqual(data['candidate']['penalized_mae64'], 48.)
        self.assertEqual(data['baseline']['penalized_mae64'], 8.)
        empty = score(truth, rgb, [base, (np.zeros(4), rgb)])
        self.assertEqual(empty['candidate']['coverage_pct'], 0)
        self.assertEqual(empty['candidate']['penalized_mae64'], 64.)
        self.assertIsNone(empty['baseline']['shared_mae_rgb255'])
        json.dumps(empty, allow_nan=False)

    def test_jump_near_image_edge_beats_shifted_control(self):
        img = np.zeros((32, 32, 3), np.uint8)
        z = np.full((32, 32), np.inf, np.float32)
        z[12, 15:17] = [5., 12.]
        self.assertEqual(edge_residual(img, z).shape, (0, 3))
        img[:, 16:] = 255
        distances = edge_residual(img, z)
        self.assertEqual(distances.shape, (1, 3))
        self.assertLess(distances[0, 0], distances[0, 1:].min())

    def test_complete_capture_and_independent_vertex_color(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a, b, pc = root/'a', root/'b', root/'pointcloud'
            for path in (a, b, pc):
                path.mkdir()
            names = list('abcdef')
            projection = np.diag([4., 4., 1., 1.])[:3].ravel().tolist()
            frames = []
            for i in range(2):
                cams = []
                source = root/f'{i}.png'
                self.assertTrue(cv2.imwrite(str(source), np.full((4*H, 4*W, 3), 10+i*10, np.uint8)))
                for name in names:
                    fname = f'{i}-{name}.png'
                    shutil.copyfile(source, root/fname)
                    cams.append(dict(name=name, projection=projection, image=fname,
                                     timestamp=100000*i+1000))
                frames.append(dict(frame_id=i, lidar_timestamp=100000*i, cameras=cams))
                np.array([[5., 5., 5., 0.]], '<f4').tofile(pc/f'{i:06d}.bin')
            manifest = root/'cameras.json'
            manifest.write_text(json.dumps(dict(camera_order=names, frames=frames)))
            poses = [[i]+np.eye(4)[:3].ravel().tolist() for i in range(2)]
            np.savetxt(root/'poses.csv', poses)
            for path, color in [(a, 140), (b, 20)]:
                z = np.zeros(SHAPE, '<f4')
                z[:, 1, 1] = 5
                z.tofile(path/'000000.bin')
                np.full((*SHAPE, 3), color, np.uint8).tofile(path/'000000.bgr')
            raw = validate(root, 1, a, b)
            self.assertEqual(raw['qc']['cameras']['a']['median_offset_ms'], 1.)
            self.assertEqual(raw['qc']['cameras']['a']['source_gray_median'], 10)
            self.assertEqual(raw['qc']['cameras']['a']['source_gray_below16_pct'], 100.)
            self.assertEqual(raw['all']['targets'], 6)
            self.assertEqual(raw['all']['baseline']['shared_mae_rgb255'], 10.)
            self.assertEqual(raw['all']['candidate'], raw['all']['baseline'])
            vertices = validate(root, 1, a, b, True)
            self.assertEqual(vertices['all']['baseline']['penalized_mae64'], 64.)
            self.assertEqual(vertices['all']['candidate']['penalized_mae64'], 0.)
            self.assertEqual(vertices['edge']['targets'], 0)
            json.dumps(vertices, allow_nan=False)
            frames[1]['cameras'][0]['image'] = frames[0]['cameras'][0]['image']
            manifest.write_text(json.dumps(dict(camera_order=names, frames=frames)))
            with self.assertRaisesRegex(ValueError, 'No strictly future'):
                validate(root)
            poses[1][1] = -1
            np.savetxt(root/'poses.csv', poses)
            with self.assertRaisesRegex(ValueError, 'rotation'):
                capture(root)


if __name__ == '__main__':
    unittest.main()
