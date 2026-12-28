import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
try:
    import numpy as np

    from tools.reconstruction.dataset import (
        camera_matrices,
        local_points,
        project,
        seed_cloud,
        static_scan,
    )
except ImportError:
    if __name__ == '__main__':
        sys.exit(77)
    raise unittest.SkipTest('Requires numpy, scipy and OpenCV')

from tools.nuscenes.prepare_continuous import nu, synchronize
from tools.reconstruction.benchmark import check_cameras
from tools.reconstruction.prepare_v71 import (
    local_points,
    object_table,
    training_rows,
    world_points,
)


class Reconstruction(unittest.TestCase):
    def test_async_split_excludes_entire_sensor_group(self):
        frames = [{'lidar_timestamp': t, 'cameras': [
            {'name': name, 'timestamp': t+1} for name in nu.CAMERA_ORDER]} for t in [100, 200]]
        rows = [(name, {'timestamp': t+(name != nu.LIDAR_SENSOR)})
                for t in [100, 150, 200] for name in [nu.LIDAR_SENSOR, *nu.CAMERA_ORDER]]
        self.assertEqual(training_rows(rows, frames, 2), rows[:14])
        with self.assertRaises(ValueError):
            training_rows(rows[:-1], frames, 2)
        with self.assertRaises(ValueError):
            training_rows(rows+[rows[-1]], frames, 2)

    def test_instance_moves_only_its_local_returns(self):
        points = np.array([[2., 4, 0], [8, 8, 0]])
        boxes = [[0, 2, 3, 0, 4, 2, 2, np.pi/2]]
        local, ids = local_points(points, boxes)
        np.testing.assert_array_equal(ids, [1, 0])
        np.testing.assert_allclose(local[0], [1, 0, 0], atol=1e-6)
        xyz, valid = world_points(local, ids, object_table(boxes, 2))
        np.testing.assert_allclose(xyz, points)
        self.assertTrue(valid.all())
        moved = object_table([[0, 3, 4, 0, 4, 2, 2, 0]], 2)
        np.testing.assert_allclose(world_points(local, ids, moved)[0], [[4, 4, 0], [8, 8, 0]])
        self.assertEqual(world_points(local, ids, object_table([], 2))[1].tolist(), [False, True])

    def test_reject_unpaired_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/'a', Path(tmp)/'b'
            a.mkdir()
            b.mkdir()
            for d in (a, b):
                (d/'0.json').write_text('{"timestamp_ns":1}')
            check_cameras(a, b, 1)
            (b/'0.json').write_text('{"timestamp_ns":2}')
            with self.assertRaises(ValueError):
                check_cameras(a, b, 1)

    def test_no_fabricated_or_duplicate_frames(self):
        streams = {k: [{'timestamp': t} for t in (1, 100001, 200001, 300001)]
                   for k in [nu.LIDAR_SENSOR, *nu.CAMERA_ORDER]}
        streams['CAM_FRONT'] = [{'timestamp': t} for t in (1, 150001, 300001)]
        frames = synchronize(streams)
        self.assertEqual([f[nu.LIDAR_SENSOR]['timestamp'] for f in frames], [1, 100001, 300001])
        streams['CAM_FRONT'].reverse()
        with self.assertRaises(ValueError):
            synchronize(streams)

    def test_camera_world_to_pixel(self):
        pose = np.eye(4)
        pose[:3, 3] = (4, -1, 1)
        p = np.array([[100., 0, 60, -30], [0, 110, 40, 0], [0, 0, 1, 0]])
        k, view = camera_matrices({'projection': p.ravel()}, pose, .25)
        ids, x, y, z = project(np.array([[4., -1, 11], [4, -1, -2]]), k, view, 30, 20)
        self.assertEqual(ids.tolist(), [0])
        self.assertEqual((x[0], y[0]), (14, 10))
        self.assertAlmostEqual(z[0], 10)

    def test_dynamic_masks_and_plane(self):
        points = np.array([[0., 2, 0], [2, 0, 0]])
        xyz, corners = static_scan(points, [[1, 0, 0, 0, 5, 2, 2, np.pi/2]])
        np.testing.assert_array_equal(xyz, points[1:])
        self.assertEqual(corners.shape, (1, 8, 3))
        plane = np.zeros((100, 6), np.float32)
        plane[:, :2] = np.indices((10, 10)).reshape(2, -1).T
        cloud, normals, radius = seed_cloud(plane, 80, np.random.default_rng(0))
        self.assertEqual(len(cloud), 80)
        self.assertTrue((radius > 0).all())
        np.testing.assert_allclose(normals[:, 2], 1)


if __name__ == '__main__':
    unittest.main()
