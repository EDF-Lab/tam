# SPDX-FileCopyrightText: 2025-2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

r"""Implements Wavelet effects (Time-Frequency analysis)."""

import math
from typing import Optional, Tuple, Union
import torch
from tam.common.utils import TORCH_DEVICE
from ._base_effects import BaseEffect
from ._cyclic import wrap_periodic_tensor
from ._placement import PLACEMENTS, clean_choice, quantile_grid
from ._temporal_utils import eval_1d_dedup

#: <init_wavelet>
class WaveletEffect(BaseEffect):
    r"""
    Implements a Wavelet effect using the Ricker wavelet (Ricker, 1951).

    Unlike Fourier basis functions which are global, wavelets are localized 
    in both time and frequency. This effect generates a grid of wavelets 
    shifted in time (translation tau) and dilated in width (scale s).

    Attributes:
        n_scales (int): Number of distinct width levels.
        n_locations (int): Number of time centers per scale.
        backbone (bool): Adds one linear column, unpenalised: the feature held at the edges of its training range and
            centred on its training mean, so that the effect stays flat beyond the data and apart from the intercept.
    """

    def __init__(
        self, 
        feature_name: str, 
        n_scales: int, 
        n_locations: int, 
        lambda_p: float,
        extrapolate: str,
        cyclic: bool = False,
        period: Optional[Union[str, float, Tuple[float, float]]] = None,
        loc_strategy: str = "uniform",
        backbone: bool = False,
    ):
        """Initializes the wavelet effect."""
        super().__init__(feature_name, "wavelet", lambda_p, extrapolate)
        self.n_scales = n_scales
        self.n_locations = n_locations
        self.cyclic = bool(cyclic)
        self.period = period
        self.loc_strategy = clean_choice(loc_strategy, PLACEMENTS, f"locations of w({feature_name})")
        if self.cyclic and self.loc_strategy == "quantile":
            raise ValueError(f"w({feature_name}): quantile locations are not available for a cyclic wavelet.")
        self._cyclic_a = -1.0
        self._cyclic_period = 2.0
        self.backbone = bool(backbone)
        if self.cyclic and self.backbone:
            raise ValueError(f"w({feature_name}): a linear backbone is not available for a cyclic wavelet.")
        self._backbone_stats = None
        
        self.scale_factors = torch.pow(
            2.0, 
            -torch.arange(n_scales, device=TORCH_DEVICE, dtype=torch.get_default_dtype())
        )
        
        self.locations = None
        self.real_scales = None

    def summary_details(self) -> str:
        base = f"Scales={self.n_scales}, Locs={self.n_locations}"
        base += ", cyclic" if self.cyclic else ""
        base += ", linear backbone" if getattr(self, "backbone", False) else ""
        return base + (", quantile" if getattr(self, "loc_strategy", "uniform") == "quantile" else "")

    def initialize(self, x_cols: torch.Tensor) -> None:
        r"""Sets the time-scale grid from the full training tensor, not from the first chunk or a one-row memory probe."""
        if self.locations is None:
            self._init_grid(x_cols, is_dummy=False)

    def get_n_coeffs(self) -> int:
        return self.n_scales * self.n_locations + int(getattr(self, "backbone", False))

    def _init_grid(self, x_data: torch.Tensor, is_dummy: bool = False):
        """Initializes the time-scale grid."""
        dtype = torch.get_default_dtype()
        if self.cyclic:
            if self.period is not None:
                x_min, x_max = -1.0, 1.0
            else:
                valid_x = x_data[torch.isfinite(x_data)]
                if len(valid_x) == 0:
                    x_min, x_max = -1.0, 1.0
                else:
                    x_min, x_max = float(valid_x.min().item()), float(valid_x.max().item())
                if x_max <= x_min:
                    if is_dummy:
                        x_min, x_max = -1.0, 1.0
                    else:
                        raise ValueError(
                            f"Cyclic WaveletEffect w({self.feature_name}) requires strictly positive domain span, got [{x_min}, {x_max}]."
                        )
            span = float(x_max - x_min)
            locs = float(x_min) + (
                torch.arange(self.n_locations, device=x_data.device, dtype=dtype) / float(self.n_locations)
            ) * span
            r_scales = self.scale_factors.to(device=x_data.device, dtype=dtype) * (span * 0.2)
            if not is_dummy:
                self.locations = locs
                self.real_scales = r_scales
                self._cyclic_a = float(x_min)
                self._cyclic_period = span
            return locs, r_scales

        x_min, x_max = x_data.min(), x_data.max()
        span = x_max - x_min
        if span == 0: span = 1.0
        
        locs = torch.linspace(
            x_min, x_max, self.n_locations, 
            device=x_data.device, dtype=dtype
        )
        r_scales = self.scale_factors.to(x_data.device) * (span * 0.2)

        if getattr(self, "loc_strategy", "uniform") == "quantile" and self.n_locations > 1:
            valid_x = x_data[torch.isfinite(x_data)].detach().cpu().double().numpy()
            grid = None
            if valid_x.size:
                grid = quantile_grid(valid_x, float(valid_x.min()), float(valid_x.max()), self.n_locations - 1, 0.05)
            if grid is not None:
                locs = torch.tensor(grid, device=x_data.device, dtype=dtype)
                r_scales = self._local_widths(locs, float(grid[-1] - grid[0]))
        
        # Safeguard: Do not permanently save the grid if probed by the memory estimator
        if not is_dummy:
            self.locations = locs
            self.real_scales = r_scales
            if getattr(self, "backbone", False):
                self._backbone_stats = self._training_range(x_data)
            
        return locs, r_scales
#: </init_wavelet>

#: <backbone>
    @staticmethod
    def _training_range(x_data: torch.Tensor) -> Tuple[float, float, float]:
        """Lowest, highest and mean value of the feature on the training rows."""
        valid_x = x_data[torch.isfinite(x_data)]
        if len(valid_x) == 0:
            return 0.0, 0.0, 0.0
        return float(valid_x.min().item()), float(valid_x.max().item()), float(valid_x.double().mean().item())

    def _add_backbone(self, psi: torch.Tensor, x_col: torch.Tensor) -> torch.Tensor:
        """``psi`` with the linear column appended (zeros while the training range is not known, as in a memory probe)."""
        if not getattr(self, "backbone", False):
            return psi
        if self._backbone_stats is None:
            line = torch.zeros_like(x_col)
        else:
            low, high, mean = self._backbone_stats
            line = x_col.clamp(min=low, max=high) - mean
        return torch.cat([psi, line.to(dtype=psi.dtype).unsqueeze(-1)], dim=-1)
#: </backbone>

    def _local_widths(self, locs: torch.Tensor, span: float) -> torch.Tensor:
        r"""Widths ``(n_scales, n_locations)``: the dilation times twice the local spacing of the centres, within
        ``[0.01, 0.5]`` of the span."""
        gaps = locs[1:] - locs[:-1]
        spacing = torch.cat([gaps[:1], 0.5 * (gaps[1:] + gaps[:-1]), gaps[-1:]])
        base = (2.0 * spacing).clamp(min=0.01 * span, max=0.5 * span)
        return self.scale_factors.to(device=locs.device, dtype=locs.dtype)[:, None] * base[None, :]

#: <feature_map>
    def build_feature_map(self, x_col: torch.Tensor) -> torch.Tensor:
        """Builds the pure-tensor Wavelet feature map."""
        # Detect if this is a 1-sample dummy tensor used for memory estimation
        is_dummy = x_col.shape[-1] == 1 if x_col.dim() > 0 else False
        
        if self.locations is None:
            locs, r_scales = self._init_grid(x_col, is_dummy)
        else:
            locs, r_scales = self.locations, self.real_scales
            
        s = r_scales.to(device=x_col.device, dtype=torch.get_default_dtype())
        # one width per scale, or (quantile locations) one per scale and location
        s = s.view(1, s.shape[0], -1)
        locs_expanded = locs.to(device=x_col.device, dtype=torch.get_default_dtype()).view(1, 1, -1)

        if self.cyclic:
            period_len = self._cyclic_period if self.locations is not None else 2.0
            a_val = self._cyclic_a if self.locations is not None else -1.0
            x_eval = wrap_periodic_tensor(x_col, a_val, period_len)
            m_wrap = min(64, max(1, int(math.ceil(9.0 * float(r_scales.max().item()) / period_len))))
            m_shifts = (
                torch.arange(-m_wrap, m_wrap + 1, device=x_col.device, dtype=torch.get_default_dtype())
                .view(1, 1, 1, -1)
                * period_len
            )

            def _eval_cyclic(xv: torch.Tensor) -> torch.Tensor:
                x_expanded = xv.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                z = (x_expanded - locs_expanded.unsqueeze(-1) - m_shifts) / s.unsqueeze(-1)
                psi = ((1.0 - z**2) * torch.exp(-0.5 * z**2)).sum(dim=-1) / torch.sqrt(s)
                return psi.reshape(*xv.shape, -1)

            return eval_1d_dedup(x_eval, _eval_cyclic)

        def _eval(xv: torch.Tensor) -> torch.Tensor:
            x_expanded = xv.unsqueeze(-1).unsqueeze(-1)
            z = (x_expanded - locs_expanded) / s
            psi = (1 - z**2) * torch.exp(-0.5 * z**2) / torch.sqrt(s)
            return self._add_backbone(psi.reshape(*xv.shape, -1), xv)

        return eval_1d_dedup(x_col, _eval)
#: </feature_map>

#: <penalty_matrix>
    def build_penalty_matrix(self) -> torch.Tensor:
        r"""
        Builds the scale-dependent penalty matrix.
        """
        blocks = []
        
        for s_factor in self.scale_factors:
            weight = self.lambda_p / (s_factor ** 2)
            block = torch.ones(
                self.n_locations, device=TORCH_DEVICE, dtype=torch.get_default_dtype()
            ) * weight
            blocks.append(block)
        if getattr(self, "backbone", False):  # the straight line is not penalised
            blocks.append(torch.zeros(1, device=TORCH_DEVICE, dtype=torch.get_default_dtype()))

        diag = torch.cat(blocks)
        return torch.diag(diag)
#: </penalty_matrix>