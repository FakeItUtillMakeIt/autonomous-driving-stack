"""Optional PyTorch/gsplat tests. The geometry tests run on CPU."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
try:
    import numpy as np
    import torch

    from tools.reconstruction.compare_quality import paired
    from tools.reconstruction.export_native import export
    from tools.reconstruction.quality import Capture, corrected, visible
    from tools.reconstruction.scene import frame_model
except ModuleNotFoundError as error:
    if error.name not in ('torch', 'gsplat', 'cv2', 'numpy', 'scipy'):
        raise
    if __name__ == '__main__':
        sys.exit(77)
    raise unittest.SkipTest('Requires the offline 3DGS environment') from error


class Quality(unittest.TestCase):
    def test_native_scene_export_preserves_rotation_and_ids(self):
        model = {'xyz': torch.tensor([[1., 2., 3.]]), 'ids': torch.tensor([0]), 'timestamps_ns': [111],
                 'replay': torch.tensor([[[0., 0., 0., 1., 0.]]]), 'quat': torch.tensor([[1., 0., 0., 1.]]),
                 'log_scale': torch.log(torch.tensor([[1., 2., 3.]])), 'opacity': torch.zeros(1),
                 'dc': torch.zeros(1, 3), 'sh': torch.zeros(1, 8, 3)}
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'model.pt'
            dest = Path(tmp)/'scene.rvgs'
            torch.save(model, source)
            export(source, dest)
            data = dest.read_bytes()
            header = struct.unpack_from('<8s4IQI', data)
            self.assertEqual(header, (b'RVGS0001', 1, 1, 1, 9, 111, 0))
            geom = struct.unpack_from('<10f', data, 36+20)
            np.testing.assert_allclose(geom, [1, 2, 3, 4, 0, 0, 1, 0, 9, .5], atol=1e-5)
            self.assertEqual(len(data), 36+20+40+108)
            with self.assertRaises(FileExistsError):
                export(source, dest)
            model['ids'][0] = 1
            torch.save(model, source)
            with self.assertRaises(ValueError):
                export(source, Path(tmp)/'bad.rvgs')

    @patch('tools.reconstruction.compare_quality.frame_model', lambda model: model)
    def test_edge_score_uses_measured_photo_edges_for_both_models(self):
        photo = np.zeros((4, 6, 3), np.uint8)
        photo[:, 3:] = 255
        depth = torch.zeros(4, 6)
        depth[1, 1:4] = 5
        mask = torch.ones_like(depth)
        mask[1, 3] = 0
        alpha = torch.ones_like(depth)
        error = torch.zeros(4, 6, 3)
        error[1, 1] = 1
        error[1, 2] = .1
        views = [(None, None, photo, mask, depth)]
        results = [(err, depth, alpha, depth, mask) for err in (error, error/2)]
        with patch('tools.reconstruction.compare_quality.evaluate_view', side_effect=results):
            scores = paired([{'ids': 0}, {'ids': 0}], views)
        self.assertEqual((scores['measured'], scores['edges']), (2, 1))
        self.assertAlmostEqual(scores['reference']['edge_psnr_db'], 20, places=5)
        self.assertAlmostEqual(scores['candidate']['edge_psnr_db'], 26.0206, places=5)

    @patch('tools.reconstruction.quality.gpu', lambda a: torch.as_tensor(a, dtype=torch.float32))
    def test_native_frame_keeps_edges_and_nearest_depth(self):
        capture = Capture.__new__(Capture)
        capture.images = np.zeros((1, 900, 1600, 3), np.uint8)
        capture.images[0, -1, -1, 1] = 255
        capture.views = torch.eye(4)[None]
        capture.intrinsics = np.array([[[1200., 0., 800.], [0., 1150., 450.], [0., 0., 1.]]])
        capture.points = [np.array([[1599, 899, 7], [1599, 899, 4], [0, 0, 9],
                                    [1600, 0, 5], [22, 900, 2]], dtype='f')]
        rng = np.random.default_rng(42)
        k, image, depth = capture.sample(0, 1, rng, full=True)
        np.testing.assert_array_equal(k.numpy(), capture.intrinsics[0])
        self.assertEqual(image.shape, (900, 1600, 3))
        self.assertEqual(float(image[-1, -1, 1]), 1)
        self.assertEqual(int(depth.count_nonzero()), 2)
        self.assertEqual(float(depth[-1, -1]), 4)
        self.assertEqual(float(depth[0, 0]), 9)
        k, image, depth = capture.sample(0, 2, rng)
        self.assertEqual(image.shape, (450, 800, 3))
        self.assertEqual(float(k[0, 0]), 600)
        self.assertEqual(float(depth[-1, -1]), 4)
        with self.assertRaises(ValueError):
            capture.sample(0, 2, rng, full=True)

    def test_native_frustum_includes_bottom_right(self):
        data = torch.zeros(2, 38)
        data[:, :3] = torch.tensor([[7., 4., 10.], [10., 8., 10.]])
        ids = torch.zeros(2, dtype=torch.long)
        table = torch.tensor([[0., 0., 0., 1., 0.]])
        lens = torch.tensor([[1000., 0, 800], [0, 1000, 450], [0, 0, 1]])
        args = (data, ids, table, torch.eye(4), lens, 2)
        self.assertEqual(visible(*args, 1600, 900).tolist(), [0])
        self.assertEqual(visible(*args, 800, 450).tolist(), [])

    def test_pose_is_bounded_and_differentiable(self):
        raw = torch.zeros(6, requires_grad=True)
        pose = corrected(torch.eye(4), raw)
        torch.testing.assert_close(pose, torch.eye(4))
        (pose[0, 1]+pose[1, 3]).backward()
        self.assertLess(float(raw.grad[5]), 0)
        self.assertGreater(float(raw.grad[1]), 0)
        pose = corrected(torch.eye(4), torch.full((6,), 100.))
        self.assertLessEqual(float(pose[:3, 3].abs().max()), .04)
        torch.testing.assert_close(pose[:3, :3].T @ pose[:3, :3], torch.eye(3))

    def test_actor_snapshot_and_frustum_do_not_mutate_model(self):
        ids = torch.tensor([0, 1, 2])
        # Second actor is absent. First actor is rotated by 90 degrees.
        table = torch.tensor([[0., 0, 0, 1, 0], [2., 1, 10, 0, 1], [0., 0, 0, 0, 0]])
        data = torch.zeros(3, 38)
        data[:, :3] = torch.tensor([[0., 0, 10], [1., 0, 0], [0., 0, 5]])
        data[:, 3] = 1
        original = data.clone()
        lens = torch.tensor([[400., 0, 400], [0, 400, 225], [0, 0, 1]])
        idx = visible(data, ids, table, torch.eye(4), lens, 1)
        self.assertEqual(idx.tolist(), [0, 1])
        p = {'xyz': data[:, :3], 'quat': data[:, 3:7], 'log_scale': data[:, 7:10],
             'opacity': data[:, 10], 'dc': data[:, 11:14], 'sh': data[:, 14:].view(3, 8, 3),
             'ids': ids, 'replay': table[None]}
        self.assertEqual(len(frame_model(p)['xyz']), 1)
        frame = frame_model(p, 0)
        torch.testing.assert_close(frame['xyz'], torch.tensor([[0., 0, 10], [2., 2, 10]]))
        torch.testing.assert_close(frame['quat'][1], torch.tensor([.5**.5, 0, 0, .5**.5]))
        torch.testing.assert_close(original, data)


if __name__ == '__main__':
    unittest.main()
