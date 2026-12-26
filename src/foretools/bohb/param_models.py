from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

from .utils import (
    _clamp,
    _reflect_into_bounds,
    inv_yeojohnson,
    safe_log,
    safe_normalize,
    yeojohnson_forward,
    yeojohnson_log_jacobian,
)


class BaseParamModel:
    kind: str

    def sample(self) -> Any:
        raise NotImplementedError

    def log_pdf(self, x: Any) -> float:
        raise NotImplementedError

    def log_pdf_batch(self, values):
        return np.fromiter(map(self.log_pdf, values), dtype=float, count=len(values))


class _NumericModel(BaseParamModel):
    """Shared Gaussian kernels and prior mixing for integer and float parameters."""

    def log_pdf(self, x):
        return float(self.log_pdf_batch([x])[0])

    def _density(self, values, scale):
        if self.kind.startswith("prior_only"):
            return np.full(
                values.shape, self.log_prior_model_space(self.param), dtype=float
            )
        if self.kind.startswith("single"):
            kde = norm.logpdf(values, loc=self.mu, scale=scale)
        else:
            bw = self.bw
            if self.local_bandwidth:
                bw = np.array(
                    [
                        self.local_bw_func(x, self.vals, bw, k=self.local_bandwidth_k)
                        for x in values
                    ]
                )[:, None]
            z = (values[:, None] - self.vals) / bw
            components = -0.5 * z * z - np.log(bw) - 0.5 * np.log(2 * np.pi)
            kde = logsumexp(components, b=self.w, axis=1)
            if self.w is None:
                kde -= safe_log(len(self.vals))
        return kde

    def _mix(self, kde):
        if self.prior_w <= 0 or self.kind.startswith("prior_only"):
            return kde
        return np.logaddexp(
            kde + safe_log(1 - self.prior_w),
            self.log_prior_model_space(self.param) + safe_log(self.prior_w),
        )


@dataclass
class FloatModel(_NumericModel):
    kind: str
    param: str
    prior_w: float
    mu: float | None
    vals: np.ndarray | None
    bw: float | None
    w: np.ndarray | None
    min_bandwidth: float
    local_bandwidth: bool
    local_bandwidth_k: int
    transform: Callable[[float, str], float]
    inv_transform: Callable[[float, str], float]
    float_bounds: Callable[[str], tuple[float, float]]
    sample_prior_model_space: Callable[[str], float]
    log_prior_model_space: Callable[[str], float]
    sample_mixture_1d: Callable[[np.ndarray, float, np.ndarray | None], float]
    local_bw_func: Callable[[float, np.ndarray, float, int], float]
    rng: np.random.Generator
    warp_lmbda: float | None = None

    def sample(self) -> Any:
        lo, hi = self.float_bounds(self.param)
        if self.kind == "prior_only_float" or (
            self.prior_w > 0 and self.rng.random() < self.prior_w
        ):
            x = self.sample_prior_model_space(self.param)
        else:
            if self.kind == "single_float":
                lo, hi = self.float_bounds(self.param)
                domain = max(1e-6, hi - lo)
                x = float(self.rng.normal(loc=self.mu, scale=domain * 0.1))
            else:
                x = self.sample_mixture_1d(self.vals, float(self.bw), self.w)

            if self.warp_lmbda is not None:
                x = inv_yeojohnson(float(x), self.warp_lmbda)

        x = _reflect_into_bounds(float(x), lo, hi)
        return self.inv_transform(x, self.param)

    def log_pdf_batch(self, values):
        raw = np.array([self.transform(float(x), self.param) for x in values])
        lo, hi = self.float_bounds(self.param)
        # Bounds and the uniform prior live in the original model space.
        if self.warp_lmbda is None:
            kde = self._density(raw, max(1.0, self.min_bandwidth))
        else:
            warped = yeojohnson_forward(raw, self.warp_lmbda)
            kde = self._density(
                warped, max(1.0, self.min_bandwidth)
            ) + yeojohnson_log_jacobian(raw, self.warp_lmbda)
        distance = np.maximum(lo - raw, raw - hi)
        return np.where(distance > 1e-6, -10 * distance, self._mix(kde))


@dataclass
class IntModel(_NumericModel):
    kind: str
    param: str
    lo: int
    hi: int
    prior_w: float
    mu: float | None
    vals: np.ndarray | None
    bw: float | None
    w: np.ndarray | None
    local_bandwidth: bool
    local_bandwidth_k: int
    sample_prior_model_space: Callable[[str], float]
    log_prior_model_space: Callable[[str], float]
    sample_mixture_1d: Callable[[np.ndarray, float, np.ndarray | None], float]
    local_bw_func: Callable[[float, np.ndarray, float, int], float]
    rng: np.random.Generator
    probs: dict[Any, float] | None = None

    def sample(self) -> Any:
        if self.kind == "int_discrete":
            keys = list(self.probs.keys())
            p = safe_normalize(np.array([self.probs[k] for k in keys], dtype=float))
            idx = int(self.rng.choice(len(keys), p=p))
            return int(keys[idx])

        if self.kind == "prior_only_int":
            x = self.sample_prior_model_space(self.param)
        else:
            if self.prior_w > 0 and self.rng.random() < self.prior_w:
                x = self.sample_prior_model_space(self.param)
            elif self.kind == "single_int":
                domain = max(1.0, float(self.hi - self.lo))
                x = float(self.rng.normal(loc=self.mu, scale=max(1.0, domain * 0.1)))
            else:
                x = self.sample_mixture_1d(self.vals, float(self.bw), self.w)

        x = int(round(_reflect_into_bounds(float(x), float(self.lo), float(self.hi))))
        return int(_clamp(x, self.lo, self.hi))

    def log_pdf_batch(self, values):
        if self.kind == "int_discrete":
            return np.array(
                [safe_log(float(self.probs.get(int(x), 1e-12))) for x in values]
            )
        return self._mix(
            self._density(
                np.asarray(values, dtype=float), max(1.0, (self.hi - self.lo) * 0.1)
            )
        )


@dataclass
class CatModel(BaseParamModel):
    kind: str
    probs: dict[Any, float]
    rng: np.random.Generator

    def sample(self) -> Any:
        keys = list(self.probs.keys())
        p = safe_normalize(np.array([self.probs[k] for k in keys], dtype=float))
        idx = int(self.rng.choice(len(keys), p=p))
        return keys[idx]

    def log_pdf(self, x: Any) -> float:
        p = float(self.probs.get(x, 1e-12))
        return float(safe_log(p))
