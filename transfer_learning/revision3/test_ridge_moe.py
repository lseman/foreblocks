import unittest
import torch
from ridge_moe import ResidualMoE, episode
from transformer_dev import errors, windows


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.o = torch.load(
            "cache/A2026-01-01.pt", map_location="cpu", weights_only=False
        )
        cls.i = cls.o["names"].index("AAFGO")

    def test_forecast_has_no_future_inputs(self):
        o, i = self.o, self.i
        end = o["ns"]
        a = episode(o, i, end, o["n"], raw=True)
        changed = dict(o, Y=o["Y"].clone())
        changed["Y"][i, end - 1 :] += 10
        b = episode(changed, i, end, o["n"], raw=True)
        for j in [0, 1, 3, 4]:
            torch.testing.assert_close(a[j], b[j])
        self.assertFalse(torch.equal(a[2], b[2]))

    def test_ridge_and_initialization(self):
        o, i = self.o, self.i
        end = o["ns"]
        x, r, e, vol, s = episode(o, i, end, o["n"])
        parts = [
            windows(o, i, a, b, s)
            for a, b in [
                (end - 552, end - 185),
                (end - 180, end - 5),
                (end - 1, o["n"] - 5),
            ]
        ]
        torch.testing.assert_close(e * vol, errors(None, parts)[1])
        for mixture in [True, False]:
            model = ResidualMoE(mixture=mixture)
            torch.testing.assert_close(model(x[:8], r[:8]), torch.zeros(8, 5))


if __name__ == "__main__":
    unittest.main()
