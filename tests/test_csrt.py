"""Numerical tests using small spectra and the actual detector geometry."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from csrt_fuse import CSRTFuse, MSIConditionedPrior, load_model, save_model
from csrt_fuse.checkpoint import coefficients_from_array
from csrt_fuse.data import Scene, split_box
from csrt_fuse.fitting import EXCLUDED, fit_coefficients
from csrt_fuse.geometry import geometry, spectral
from csrt_fuse.interventions import evaluate_four_sign_responses
from csrt_fuse.metrics import evaluate
from csrt_fuse.prior import as_image_tensor
from csrt_fuse.responses import ResponseBasis, build_response_maps, collect_statistics


def example(scale):
    rng = np.random.default_rng(27)
    b = 10
    cube = rng.uniform(0.05, 0.6, (84, 84, b)).astype("f")
    ds = Scene(cube, "Sample", "train", scale)
    torch.manual_seed(4)
    R = spectral(b)
    moments = dict(
        mu=np.full(b, 0.17),
        gain=np.linalg.solve(R @ R.T, R),
        axes=np.linalg.qr(rng.normal(size=(b, b)))[0],
        ratios=np.geomspace(0.001, 10, b),
    )
    main, aux = [MSIConditionedPrior(b, scale, moments) for _ in range(2)]
    coef = rng.normal(0, 0.035, 24)
    model = CSRTFuse(main, aux, rng.normal(0, 0.001, (b, b)), coef)
    return model, ds, coef


class FusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_protocol(self):
        self.assertEqual(split_box("PaviaU", "train"), (5, 2, 317, 338))
        self.assertEqual(split_box("Houston18", "val"), (3, 567, 207, 711))
        self.assertEqual(split_box("Chikusei", "test"), (1912, 3, 2512, 2331))
        for q in (3, 4):
            A = geometry(q).A
            np.testing.assert_allclose(A @ np.ones(5184), 1.0, atol=1e-12)
            self.assertEqual(A.shape, ((72 // q) ** 2, 5184))

    def test_coefficients(self):
        raw = np.zeros(40)
        raw[0] = 1
        raw[[3, 21, 30, 38]] = [1.0, 2.0, 3.0, 4.0]
        c = coefficients_from_array(raw)
        self.assertEqual(c.shape, (24,))
        np.testing.assert_array_equal(c[[2, 8, 17, 23]], [1.0, 2.0, 3.0, 4.0])
        raw[4] = 1
        with self.assertRaises(ValueError):
            coefficients_from_array(raw)

    @torch.inference_mode()
    def test_compact_maps_and_reload(self):
        for q in (4, 3):
            model, ds, c = example(q)
            H, M, _ = ds.tile(0, 0)
            z = torch.from_numpy(H).reshape(-1, ds.b)
            m = as_image_tensor(M[None], "cpu")
            images, _, _ = build_response_maps(
                model, ResponseBasis(model), z, m, torch.zeros_like(z), torch.ones(len(z), 1)
            )
            expected = np.einsum("i,ijb->jb", np.r_[1, c], images.numpy()).reshape(72, 72, ds.b)
            result = model(H, M)
            self.assertEqual(result.dtype, np.float32)
            np.testing.assert_allclose(result, expected, atol=2e-6, rtol=1e-5)
            with tempfile.TemporaryDirectory() as root:
                path = Path(root) / f"Sample_x{q}_s17.pt"
                save_model(model, path, scene="Sample", seed=17)
                restored = load_model(scene="Sample", root=root, scale=q)
                np.testing.assert_array_equal(result, restored(H, M))
                with self.assertRaises(ValueError):
                    load_model(path, scale=7 - q)
            with self.assertRaises(ValueError):
                model(H[:-1], M)
            invalid = M.copy()
            invalid[0, 0] = np.nan
            with self.assertRaises(ValueError):
                model(H, invalid)

    def test_nullspace_invariance(self):
        model, ds, c = example(4)
        H, M, _ = ds.tile(0, 0)
        R = ds.r
        rng = np.random.default_rng(3)
        perturbation = rng.normal(0, 0.01, H.shape)
        perturbation -= (perturbation @ R.T) @ np.linalg.solve(R @ R.T, R)
        changed = (H + perturbation).astype("f")
        c[8:16] = 0
        transfer = CSRTFuse(model.main, model.auxiliary, model.post, c)
        calibration = model(H, M) - transfer(H, M)
        self.assertGreater(np.linalg.norm(calibration), 1e-4)
        np.testing.assert_allclose(calibration, model(changed, M) - transfer(changed, M), atol=2e-6)

    def test_variants_and_noise_budget(self):
        model, ds, _ = example(4)
        stats, events = collect_statistics(model, ds, ds.tiles[:2], 17)
        for variant, excluded in EXCLUDED.items():
            c = fit_coefficients(stats, events, variant)
            self.assertTrue(np.all(c[np.asarray(list(excluded), dtype=int) - 1] == 0.0))
            x = np.r_[1.0, c[:16]]
            self.assertLessEqual(x @ stats["noise"] @ x / stats["noise"][0, 0], 1.0260001)
            self.assertTrue((abs(c[:8]) <= 0.800001).all())
            self.assertTrue((abs(c[8:]) <= 1.500001).all())

    def test_source_decomposition(self):
        model, ds, _ = example(4)
        H, M, _ = ds.tile(0, 0)
        masks = np.zeros((2, 72, 72), bool)
        masks[0, 20:26, 12:20] = True
        masks[1, 20:26, 20:28] = True
        directions = np.linalg.svd(ds.r, full_matrices=True)[2][4:6] * 0.02
        r = evaluate_four_sign_responses(model, H, M, ds.footprint(0, 0), *masks, directions)
        recovered = r["L"] + r["E"] + (1 - r["s"]) ** 2 + r["D_parallel"] + r["D_perpendicular"]
        self.assertAlmostEqual(r["J"], recovered, places=10)
        self.assertLess(r["interaction"], 1e-6)

    def test_overlapping_metrics(self):
        rng = np.random.default_rng(5)
        X = rng.uniform(0.1, 0.5, (84, 96, 8)).astype("f")
        ds = Scene(X, "Sample", "test", 4)
        truth = iter([ds.tile(*tile)[2] for tile in ds.tiles])
        score = evaluate(ds, lambda h, m: next(truth)[None])
        self.assertEqual(score["valid"], 84 * 96)
        self.assertAlmostEqual(score["RMSE"], 0.0)
        self.assertAlmostEqual(score["SSIM"], 1.0)
        self.assertEqual(score["ssim_elements"], (84 - 6) * (96 - 6) * 8)


if __name__ == "__main__":
    unittest.main()
