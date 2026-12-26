"""N-BEATS forecasting blocks.

Provides N-BEATS blocks for interpretable time series forecasting and related
basis/block components. Supports generic stacked blocks, interpretable trend
+ seasonality with fixed polynomial/Fourier bases, and N-BEATSx with exogenous
variable support via linear or TCN-based encoding.

Based on:

    Oreshkin et al., "N-BEATS: Neural basis expansion analysis for
    interpretable time series forecasting", ICLR 2020.
    Paper: https://arxiv.org/abs/1905.10437

Core API:
- NBEATSBlock: canonical N-BEATS generic block with backcast/forecast
- NBEATS: stacked generic blocks with residual learning
- NBEATSInterpretable: interpretable N-BEATS with trend + seasonality bases
- NBEATSx: N-BEATS with exogenous variable support (linear or TCN mode)

"""

import math

import torch
import torch.nn as nn

from foreblocks.studio.node_spec import node


def _coefficients(input_size, hidden_size, depth, output_size, activation, dropout):
    activations = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh}
    if activation.lower() not in activations:
        raise ValueError(f"Unknown activation {activation}")
    if min(depth, input_size, hidden_size, output_size) < 1:
        raise ValueError("Layer count and dimensions must be positive")
    layers = []
    for i in range(depth):
        layers.extend(
            [
                nn.Linear(input_size if i == 0 else hidden_size, hidden_size),
                activations[activation.lower()](),
            ]
        )
        if dropout:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers, nn.Linear(hidden_size, output_size))


@node(type_id="nbeats_block", name="N-BEATS Block", category="Popular")
class NBEATSBlock(nn.Module):
    """Generic identity basis. Outputs are the coefficients themselves."""

    def __init__(
        self,
        input_size: int,
        basis_size: int,
        hidden_size: int = 512,
        stack_layers: int = 4,
        activation: str = "relu",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_size = input_size
        self.layers = _coefficients(
            input_size,
            hidden_size,
            stack_layers,
            input_size + basis_size,
            activation,
            dropout,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        theta = self.layers(x)
        return theta[:, : self.input_size], theta[:, self.input_size :]


@node(
    type_id="nbeats",
    name="N-BEATS",
    category="Backbone",
    color="bg-gradient-to-br from-orange-600 to-orange-800",
)
class NBEATS(nn.Module):
    def __init__(
        self,
        input_size: int,  # lookback / context length
        horizon: int,  # forecast length
        hidden_size: int = 512,
        stack_layers: int = 4,
        n_blocks: int = 4,  # total number of blocks (usually 4–30)
        activation: str = "relu",
        dropout: float = 0.0,
        naive_level: bool = True,
    ):
        super().__init__()
        if n_blocks < 1:
            raise ValueError("n_blocks must be positive")
        # Naive1 level init: forecast starts at the last observed value and blocks
        # learn residual corrections (matches Nixtla/neuralforecast).
        self.naive_level = naive_level
        self.blocks = nn.ModuleList(
            [
                NBEATSBlock(
                    input_size=input_size,
                    basis_size=horizon,
                    hidden_size=hidden_size,
                    stack_layers=stack_layers,
                    activation=activation,
                    dropout=dropout,
                )
                for _ in range(n_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x.flip(-1)
        # Naive1 level: start from the last observed value (else from zero).
        forecast = x[:, -1:] if self.naive_level else x.new_zeros(x.shape[0], 1)

        for block in self.blocks:
            backcast, block_forecast = block(residual)
            residual = residual - backcast
            forecast = forecast + block_forecast

        return forecast


# ---------------------------------------------------------------------------
# Interpretable N-BEATS — trend (polynomial) + seasonality (Fourier) bases
# ---------------------------------------------------------------------------


class _InterpretableBlock(nn.Module):
    def __init__(
        self,
        input_size: int,
        backcast_basis: torch.Tensor,  # [input_size, theta_b]
        forecast_basis: torch.Tensor,  # [horizon, theta_f]
        hidden_size: int = 512,
        n_layers: int = 4,
        activation: str = "relu",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.layers = _coefficients(
            input_size,
            hidden_size,
            n_layers,
            backcast_basis.size(1) + forecast_basis.size(1),
            activation,
            dropout,
        )
        self.register_buffer("backcast_basis", backcast_basis)
        self.register_buffer("forecast_basis", forecast_basis)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        forecast_weights, backcast_weights = self.layers(x).split(
            [self.forecast_basis.size(1), self.backcast_basis.size(1)], dim=-1
        )
        backcast = backcast_weights @ self.backcast_basis.T
        forecast = forecast_weights @ self.forecast_basis.T
        return backcast, forecast


def _trend_basis(length: int, degree: int) -> torch.Tensor:
    t = torch.arange(length, dtype=torch.float32) / max(length, 1)
    return torch.stack([t**i for i in range(degree + 1)], dim=1)  # [length, degree+1]


def _seasonality_basis(
    length: int, horizon: int, n_harmonics: int, *, past: bool
) -> torch.Tensor:
    """Use a single frequency grid on both sides of the forecast origin."""
    if n_harmonics < 1 or horizon < 1:
        raise ValueError("n_harmonics and horizon must be positive")
    count = max(0, math.ceil(n_harmonics * horizon / 2) - n_harmonics)
    freqs = (
        torch.arange(n_harmonics, n_harmonics + count, dtype=torch.float32)
        / n_harmonics
    )
    freqs = torch.cat([freqs.new_zeros(1), freqs])
    t = torch.arange(length, dtype=torch.float32) / horizon
    phase = (-2 if past else 2) * math.pi * t[:, None] * freqs
    return torch.cat([phase.cos(), phase.sin()], dim=1)


def _interpretable_stacks(
    input_size,
    horizon,
    trend_degree,
    n_harmonics,
    trend_count,
    season_count,
    hidden_size,
    n_layers,
    activation,
    dropout,
):
    if trend_degree < 0 or min(input_size, horizon) < 1:
        raise ValueError(
            "Require a nonnegative trend degree and positive window lengths"
        )

    def block(bc, fc):
        return _InterpretableBlock(
            input_size, bc, fc, hidden_size, n_layers, activation, dropout
        )

    trend = nn.ModuleList(
        block(
            _trend_basis(input_size, trend_degree), _trend_basis(horizon, trend_degree)
        )
        for _ in range(trend_count)
    )
    season = nn.ModuleList(
        block(
            _seasonality_basis(input_size, horizon, n_harmonics, past=True),
            _seasonality_basis(horizon, horizon, n_harmonics, past=False),
        )
        for _ in range(season_count)
    )
    return trend, season


@node(
    type_id="nbeats_interpretable",
    name="N-BEATS (Interpretable)",
    category="Backbone",
    color="bg-gradient-to-br from-orange-600 to-amber-700",
)
class NBEATSInterpretable(nn.Module):
    def __init__(
        self,
        input_size: int,
        horizon: int,
        trend_blocks: int = 3,
        season_blocks: int = 3,
        trend_degree: int = 2,
        n_harmonics: int = 5,
        hidden_size: int = 512,
        n_layers: int = 4,
        activation: str = "relu",
        dropout: float = 0.0,
        naive_level: bool = True,
    ):
        super().__init__()
        self.input_size = input_size
        self.horizon = horizon
        self.naive_level = naive_level

        # The interpretable model reuses one set of weights per stack.
        if min(trend_blocks, season_blocks) < 0 or trend_blocks + season_blocks == 0:
            raise ValueError("At least one trend or seasonal block is required")
        trend, season = _interpretable_stacks(
            input_size,
            horizon,
            trend_degree,
            n_harmonics,
            int(trend_blocks > 0),
            int(season_blocks > 0),
            hidden_size,
            n_layers,
            activation,
            dropout,
        )
        self.trend_block = trend[0] if trend_blocks else None
        self.season_block = season[0] if season_blocks else None
        self.trend_blocks = trend_blocks
        self.season_blocks = season_blocks

    def _run(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = x.flip(-1)
        # Naive1 level init (Nixtla): folded into the trend component.
        level = x[:, -1:] if self.naive_level else x.new_zeros(x.shape[0], 1)
        trend_fc = level.expand(-1, self.horizon).clone()
        season_fc = x.new_zeros(x.shape[0], self.horizon)
        for _ in range(self.trend_blocks):
            backcast, fc = self.trend_block(residual)
            residual = residual - backcast
            trend_fc = trend_fc + fc
        for _ in range(self.season_blocks):
            backcast, fc = self.season_block(residual)
            residual = residual - backcast
            season_fc = season_fc + fc
        return trend_fc + season_fc, trend_fc, season_fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._run(x)[0]

    @torch.no_grad()
    def decompose(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        total, trend, season = self._run(x)
        return {"forecast": total, "trend": trend, "seasonality": season}


# ---------------------------------------------------------------------------
# N-BEATSx — N-BEATS with exogenous variables
#   Olivares, Challu, Marcjasz, Weron, Dubrawski,
#   "Neural basis expansion analysis with exogenous variables: Forecasting
#    electricity prices with NBEATSx", IJF 2023. https://arxiv.org/abs/2104.05522
# ---------------------------------------------------------------------------


class _CausalResidual(nn.Module):
    """Two weight-normalized, dilated convolutions with a residual skip."""

    def __init__(self, inputs: int, channels: int, dilation: int):
        super().__init__()
        self.dilation = dilation
        self.convs = nn.ModuleList(
            nn.utils.parametrizations.weight_norm(
                nn.Conv1d(width, channels, 2, dilation=dilation)
            )
            for width in (inputs, channels)
        )
        self.skip = (
            nn.Identity() if inputs == channels else nn.Conv1d(inputs, channels, 1)
        )

    def forward(self, x):
        h = x
        for conv in self.convs:
            h = conv(nn.functional.pad(h, (self.dilation, 0))).relu()
        return (h + self.skip(x)).relu()


class _ExogBlock(nn.Module):
    def __init__(
        self,
        input_size: int,  # L
        horizon: int,  # H
        n_exog: int,
        mode: str = "linear",  # "linear" | "tcn"
        n_filters: int = 32,
        hidden_size: int = 512,
        n_layers: int = 4,
        activation: str = "relu",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_size = input_size
        self.horizon = horizon
        self.n_exog = n_exog
        self.mode = mode

        if mode == "tcn":
            self.encoder = nn.Sequential(
                *[
                    _CausalResidual(n_exog if i == 0 else n_filters, n_filters, 2**i)
                    for i in range(4)
                ]
            )
            self.basis_dim = n_filters
        elif mode == "linear":
            self.encoder = None
            self.basis_dim = n_exog
        else:
            raise ValueError("mode must be 'linear' or 'tcn'")

        # N-BEATSx with no feature selection or static inputs. Covariates
        # define the basis, and the target residual determines its weights.
        self.layers = _coefficients(
            input_size, hidden_size, n_layers, 2 * self.basis_dim, activation, dropout
        )

    def forward(
        self,
        y: torch.Tensor,  # [B, L]
        exog_in: torch.Tensor,  # [B, n_exog, L]
        exog_out: torch.Tensor,  # [B, n_exog, H]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        forecast_weights, backcast_weights = self.layers(y).chunk(2, dim=1)
        if self.encoder is not None:
            encoded = self.encoder(torch.cat((exog_in, exog_out), dim=-1))
            basis_in, basis_out = encoded.split((self.input_size, self.horizon), dim=-1)
        else:
            basis_in, basis_out = exog_in, exog_out  # [B, n_exog, *]

        # backcast/forecast = sum_e θ_e * basis[:, e, :]
        backcast = torch.einsum("be,bet->bt", backcast_weights, basis_in)
        forecast = torch.einsum("be,bet->bt", forecast_weights, basis_out)
        return backcast, forecast


@node(
    type_id="nbeatsx",
    name="N-BEATSx",
    category="Backbone",
    color="bg-gradient-to-br from-amber-600 to-yellow-700",
)
class NBEATSx(nn.Module):
    """Temporal linear or TCN bases from cchallu/nbeatsx without static features."""

    def __init__(
        self,
        input_size: int,
        horizon: int,
        n_exog: int = 0,
        exog_mode: str = "linear",  # "linear" | "tcn"
        trend_blocks: int = 1,
        season_blocks: int = 1,
        exog_blocks: int = 1,
        trend_degree: int = 2,
        n_harmonics: int = 5,
        n_filters: int = 32,
        hidden_size: int = 512,
        n_layers: int = 4,
        activation: str = "relu",
        dropout: float = 0.0,
        naive_level: bool = True,
    ):
        super().__init__()
        self.input_size = input_size
        self.horizon = horizon
        self.n_exog = n_exog
        self.naive_level = naive_level

        if min(trend_blocks, season_blocks, n_exog, exog_blocks) < 0 or not (
            trend_blocks or season_blocks or (exog_blocks and n_exog)
        ):
            raise ValueError(
                "Block counts must be nonnegative with at least one active block"
            )
        self.trend_stack, self.season_stack = _interpretable_stacks(
            input_size,
            horizon,
            trend_degree,
            n_harmonics,
            trend_blocks,
            season_blocks,
            hidden_size,
            n_layers,
            activation,
            dropout,
        )

        if n_exog > 0:
            self.exog_stack = nn.ModuleList(
                [
                    _ExogBlock(
                        input_size,
                        horizon,
                        n_exog,
                        mode=exog_mode,
                        n_filters=n_filters,
                        hidden_size=hidden_size,
                        n_layers=n_layers,
                        activation=activation,
                        dropout=dropout,
                    )
                    for _ in range(exog_blocks)
                ]
            )
        else:
            self.exog_stack = nn.ModuleList()

    def _run(self, y, exog_in, exog_out):
        residual = y.flip(-1)
        # Naive1 level init (Nixtla): forecast starts at the last observed value.
        level = y[:, -1:] if self.naive_level else y.new_zeros(y.shape[0], 1)
        total = level.expand(-1, self.horizon).clone()
        comps: dict[str, torch.Tensor] = {}

        ein = eout = None
        if self.exog_stack:
            if exog_in is None or exog_out is None:
                raise ValueError("NBEATSx with n_exog>0 requires exog_in and exog_out")
            if exog_in.shape != (
                len(y),
                self.input_size,
                self.n_exog,
            ) or exog_out.shape != (len(y), self.horizon, self.n_exog):
                raise ValueError("Expected covariates shaped [batch, steps, n_exog]")
            ein = exog_in.transpose(1, 2).flip(-1)
            eout = exog_out.transpose(1, 2)

        # flat ordered schedule of (block, name, is_exog)
        schedule = (
            [(b, "trend", False) for b in self.trend_stack]
            + [(b, "seasonality", False) for b in self.season_stack]
            + [(b, "exogenous", True) for b in self.exog_stack]
        )
        if self.naive_level:
            comps["level"] = level.expand(-1, self.horizon)
        for blk, name, is_exog in schedule:
            bc, fc = blk(residual, ein, eout) if is_exog else blk(residual)
            residual = residual - bc
            comps[name] = comps.get(name, 0.0) + fc
            total = total + fc
        return total, comps

    def forward(
        self,
        y: torch.Tensor,
        exog_in: torch.Tensor | None = None,
        exog_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._run(y, exog_in, exog_out)[0]

    @torch.no_grad()
    def decompose(
        self,
        y: torch.Tensor,
        exog_in: torch.Tensor | None = None,
        exog_out: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        total, comps = self._run(y, exog_in, exog_out)
        return {"forecast": total, **comps}
