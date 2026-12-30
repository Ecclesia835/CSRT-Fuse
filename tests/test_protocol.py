"""Tests for scene aggregation and two-source measurements."""

import unittest

import numpy as np

from benchmark import METRICS, summarize
from csrt_fuse.geometry import spectral
from csrt_fuse.paired_sources import select_pair
from csrt_fuse.reproduction import runs


class ProtocolTests(unittest.TestCase):
    def test_run_selection(self):
        self.assertEqual(len(set(runs())), 12)
        self.assertEqual(len(list(runs(scale=4))), 9)
        self.assertEqual(list(runs("Houston18", 3)), [("Houston18", 3, 17)])
        self.assertEqual(list(runs(scale=3, seed=43)), [])

    def test_scene_weighting(self):
        rows = [
            dict(scene=name, scale=4, seed=seed, **dict.fromkeys(METRICS, value))
            for name, seed, value in (
                ("PaviaU", 17, 1.0),
                ("PaviaU", 43, 3.0),
                ("Houston18", 17, 4.0),
                ("Chikusei", 17, 9.0),
            )
        ]
        means = {row["scene"]: row["PSNR"] for row in summarize(rows)}
        self.assertEqual(means["PaviaU"], 2.0)
        self.assertEqual(means["All"], 5.0)
        self.assertFalse(any(r["scene"] == "All" for r in summarize(rows[:-1])))

    def test_label_pair_feasibility(self):
        labels = np.zeros((72, 72), dtype=np.uint8)
        labels[10:22, 10:20] = 1
        labels[10:22, 20:30] = 2
        cube = np.random.default_rng(7).uniform(0.05, 0.4, (72, 72, 12))
        response = spectral(12)
        s, t, d, gap = select_pair(labels, cube, response)
        self.assertEqual((s.sum(), t.sum(), gap), (48, 48, 1.0))
        self.assertTrue((labels[s] == 1).all() and (labels[t] == 2).all())
        np.testing.assert_allclose(d @ response.T, 0, atol=1e-10)
        self.assertTrue((cube[s | t] >= abs(d[0])).all())
        labels[labels == 2] = 1
        self.assertIsNone(select_pair(labels, cube, response))


if __name__ == "__main__":
    unittest.main()
