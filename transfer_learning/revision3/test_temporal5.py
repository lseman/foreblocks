"""Synthetic boundary checks for the historical replication."""

import unittest
import numpy as np
import torch
from temporal5 import episode, adapt, ResidualMoE, patch_input


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.y = np.random.default_rng(4).normal(size=1800).cumsum()
        self.a, self.b = episode(self.y, 720, 1800, True)

    def test_first_forecast(self):
        x, r, e, v, s = self.b
        self.assertEqual(len(x), 1076)
        observed = ((e[0] + r[0]) * v[0] * s).numpy()
        np.testing.assert_allclose(observed, self.y[720:725] - self.y[719], atol=1e-5)
        self.assertTrue(torch.all(patch_input(x)[:, -1, 0] == 0))

    def test_future_only_affects_labels_at_first_origin(self):
        altered = self.y.copy()
        altered[720:] += 100.0
        a, b = episode(altered, 720, 1800, True)
        for before, after in zip(self.a, a):
            torch.testing.assert_close(before, after)
        for i in (0, 1, 3):
            torch.testing.assert_close(self.b[i][0], b[i][0])
        self.assertFalse(torch.equal(self.b[2][0], b[2][0]))

    def test_eligibility(self):
        self.assertIsNone(episode(np.ones(1800), 720, 1800, True))
        y = self.y.copy()
        y[720:] = np.nan
        self.assertIsNone(episode(y, 720, 1800, True))

    @unittest.skipUnless(torch.cuda.is_available(), "GPU required")
    def test_adaptation_is_paired_and_keeps_base(self):
        torch.manual_seed(1)
        net = ResidualMoE(mixture=False).cuda()
        a, b = adapt(net, self.a, 1), adapt(net, self.a, 1)
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q)
        self.assertEqual(int(net.experts[-1].weight.count_nonzero()), 0)
        self.assertGreater(int(a.experts[-1].weight.count_nonzero()), 0)


if __name__ == "__main__":
    unittest.main()
