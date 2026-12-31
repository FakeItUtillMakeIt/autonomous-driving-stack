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
    from tools.visualization import compare_scene_replay as scene
    from tools.visualization.replay_reality import check_exposure_order
    from tools.visualization.compare_reality import valid_roi
except ModuleNotFoundError as exc:
    if exc.name not in ('cv2', 'numpy'):
        raise
    if __name__ == '__main__':
        sys.exit(77)
    raise unittest.SkipTest('Needs NumPy and OpenCV') from exc


class SceneReplay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dirs = [Path(tmp.name)/name for name in ['before', 'after']]
        for folder in self.dirs:
            (folder/'cameras').mkdir(parents=True)
            for i in range(2):
                camera = dict(frame=i, timestamp_ns=i+1, width=1280, height=720, focal=600.)
                (folder/'cameras'/f'{i}.json').write_text(json.dumps(camera))

    def test_timed_gains_require_the_same_camera_order_in_every_frame(self):
        env = self.dirs[0]/'environment.bin'
        order = list('abcdef')
        frames = [dict(cameras=[dict(name=c) for c in order]) for _ in range(2)]
        env.write_bytes(b'RVENV001')
        check_exposure_order(env, frames)
        env.write_bytes(b'RVENV002')
        with self.assertRaisesRegex(ValueError, 'metrics.json'):
            check_exposure_order(env, frames)
        (env.parent/'metrics.json').write_text(json.dumps(dict(order=order)))
        check_exposure_order(env, frames)
        frames[-1]['cameras'].reverse()
        with self.assertRaisesRegex(ValueError, 'Camera order'):
            check_exposure_order(env, frames)

    def test_disjoint_regions_exclude_ego_and_borders(self):
        sites = np.zeros_like(valid_roi, np.int32)
        for boxes in scene.REGIONS.values():
            for rect in boxes:
                region = scene.crop(sites, rect, 1)
                region += 1
        self.assertEqual(sites.max(), 1)
        self.assertFalse(sites[~valid_roi].any())

    def test_validate_camera_and_preview_frame(self):
        with self.assertRaisesRegex(ValueError, 'in-range'):
            scene.compare(self.dirs, frame=2)
        (self.dirs[1]/'cameras/1.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Mismatched camera'):
            scene.compare(self.dirs)

    def test_shared_temporal_support_and_region_selection(self):
        readers = []
        for value in (20, 40):
            image = np.full((720, 1280, 3), value, np.uint8)
            image[450:550, 515:765] = 255  # ego region
            image[68:95, 480:550] = 0     # upper scene
            reader = Mock()
            reader.get.return_value = 10
            reader.read.side_effect = [(True, image*0), (True, image), (False, None)]
            readers.append(reader)
        mask = valid_roi.copy()
        mask[:, :160] = False
        warps = [(valid_roi, np.where(mask, 2., 50.)), (mask, np.where(mask, 1., 99.))]
        with patch.object(cv2, 'VideoCapture', side_effect=readers), patch.object(scene, 'temporal', side_effect=warps):
            result, sheet = scene.compare(self.dirs, frame=1)
        self.assertEqual(sheet[40, 30, 0], 20)
        self.assertEqual(sheet[40, -30, 0], 40)
        self.assertEqual(result['regions']['sky']['mean_change_pct']['sobel'], 100)
        self.assertIsNone(result['regions']['road']['mean_change_pct']['sobel'])
        for region in result['regions'].values():
            self.assertEqual(region['coverage_pct']['mean'], 50)
            self.assertEqual(region['mean_change_pct']['flow_mae'], -50)
        for reader in readers:
            reader.release.assert_called_once()


if __name__ == '__main__':
    unittest.main()
