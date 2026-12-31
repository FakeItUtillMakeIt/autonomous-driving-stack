import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
try:
    import cv2
    import numpy as np
    from tools.visualization.compare_vehicle_replay import compare, regions, temporal
except ModuleNotFoundError as e:
    if e.name not in ('cv2', 'numpy', 'scipy'):
        raise
    if __name__ == '__main__':
        sys.exit(77)
    raise unittest.SkipTest('Needs NumPy, OpenCV and SciPy') from e


class VehicleDiagnostics(unittest.TestCase):
    def setUp(self):
        self.camera = dict(eye=[0, 0, 0], focal=600, width=1280, height=720,
                           axes=[0, -1, 0, 0, 0, 1, 1, 0, 0])
        self.vehicle = [0, 12, 5, 1, 4, 2, 2, 0]
        self.layers = np.array([0, 1, 2])

    def test_projection_ego_exclusion_range_and_occlusion(self):
        def mask(*boxes):
            return regions(self.camera, boxes, self.layers, 25)[0]

        self.assertEqual(mask(self.vehicle)[310, 390], 1)
        # Screen Y must decrease for world Z above the camera.
        self.assertEqual(mask(self.vehicle)[410, 390], 0)
        ped = [1, *self.vehicle[1:]]
        self.assertFalse(mask(self.vehicle, ped).any())
        self.assertFalse(mask([0, -12, 5, 1, 4, 2, 2, 0]).any())
        self.assertFalse(mask([0, 30, 5, 1, 4, 2, 2, 0]).any())
        self.assertFalse(mask([0, 12, 0, -1, 4, 2, 2, 0]).any())

    def test_temporal_rejects_track_change(self):
        frame = np.zeros((180, 320), np.uint8)
        ids = np.zeros_like(frame, np.float32)
        ids[60:90, 100:160] = 1
        valid, error = temporal(frame, frame, ids, ids)
        np.testing.assert_array_equal(valid, ids > 0)
        self.assertFalse(error.any())
        self.assertFalse(temporal(frame, frame, ids, ids*2)[0].any())

    def test_paired_metrics_and_camera_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dirs = (root/'v1', root/'v2')
            frames = [dict(frame_id=i, lidar_timestamp=100+i) for i in range(2)]
            (root/'cameras.json').write_text(json.dumps(dict(scene='test', frames=frames)))
            (root/'offline_boxes.json').write_text(json.dumps([[self.vehicle]]*2))
            meta = dict(scene='test', version=1, lidar_us=[100, 101], actors=[dict(id=1, layer='vehicle')])
            (root/'offline_layers.json').write_text(json.dumps(meta))
            for folder in dirs:
                (folder/'cameras').mkdir(parents=True)
                for i in range(2):
                    camera = dict(self.camera, timestamp_ns=(100+i)*1000, frame=i)
                    (folder/'cameras'/f'{i}.json').write_text(json.dumps(camera))
            readers = []
            for level in [10, 20]:
                image = np.full((720, 1280, 3), level, np.uint8)
                reader = Mock()
                reader.read.side_effect = [(True, image), (True, image), (False, None)]
                reader.get.return_value = 10
                readers.append(reader)
            with patch.object(cv2, 'VideoCapture', side_effect=readers):
                report, sheet = compare(root, dirs, ['Before', 'After'], 25)
            self.assertEqual(report['rgb_mae']['mean'], 10)
            self.assertEqual(report['pairs'], 1)
            self.assertIsNone(report['mean_change_pct']['sobel'])
            self.assertEqual(report['actors'], [1])
            self.assertEqual(sheet[40, sheet.shape[1]//4, 0], 10)
            self.assertEqual(sheet[40, 3*sheet.shape[1]//4, 0], 20)
            camera['focal'] += 1
            (dirs[1]/'cameras/1.json').write_text(json.dumps(camera))
            with self.assertRaisesRegex(ValueError, 'Mismatched camera'):
                compare(root, dirs, ['Before', 'After'], 25)


if __name__ == '__main__':
    unittest.main()
