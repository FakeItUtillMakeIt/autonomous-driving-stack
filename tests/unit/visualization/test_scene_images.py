"""Training-only tests. No dataset or GPU required."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"tools/visualization"))
try:
    import torch
    from train_images import composite, load_decoder, render
except ImportError:
    if __name__ == "__main__":
        sys.exit(77)
    raise unittest.SkipTest("Training dependencies not installed")


class ImageModel(unittest.TestCase):
    def test_order_and_pixel_boundary(self):
        # Deliberately supply the far surface first.
        alpha = torch.tensor([.5, .75, .25], requires_grad=True)
        result, cover = composite(torch.tensor([1, 1, 3]), torch.tensor([7., 3., 8.]),
                                  alpha, torch.eye(3), 4)
        self.assertTrue(torch.allclose(cover, torch.tensor([0., .875, 0., .25])))
        self.assertTrue(torch.allclose(result[1, :3], torch.tensor([1/7, 6/7, 0.])))
        self.assertAlmostEqual(result[3, 3].item(), 8.)
        result[1, 1].backward()
        self.assertGreater(alpha.grad[1].item(), 0.)
        self.assertLess(alpha.grad[0].item(), 0.)
        self.assertEqual(alpha.grad[2].item(), 0.)

    def test_joint_render_gradients(self):
        rows = torch.zeros(2, 72)
        rows[:, 2:5] = torch.tensor([[.03, .04, 5.], [.08, .05, 5.2]])
        rows[0, 5:8], rows[1, 5:8] = 40, 210
        rows[:, 13] = .5
        rows[:, 20:24] = torch.tensor([.6, 0., .8, .2])
        y = torch.zeros(2, 11, requires_grad=True)
        p = torch.tensor([[50., 0, 6, 0], [0, 50., 5, 0], [0, 0, 1., 0]])
        grid = torch.arange(-3, 4)
        image, cover = render(rows, p, y, 12, 14, torch.cartesian_prod(grid, grid))
        (image[5, 6].sum()+cover[6, 7]).backward()
        self.assertTrue(torch.isfinite(y.grad).all())
        for a,b in ((0,3),(3,5),(5,7),(7,8),(8,11)):
            self.assertTrue((y.grad[:, a:b].abs().sum(1)>0).all())

    def test_export(self):
        path = ROOT/"assets/reality/image_decoder.json"
        model = json.loads(path.read_text())
        self.assertEqual(model["supervision"], "joint-image-v1")
        check = model["check"]
        inputs = torch.tensor([[0]*8+check["features"]])
        torch.testing.assert_close(load_decoder(path)(inputs)[0], torch.tensor(check["expected"]))


if __name__ == "__main__":
    unittest.main()
