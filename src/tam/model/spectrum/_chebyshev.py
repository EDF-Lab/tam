# SPDX-FileCopyrightText: 2025-2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

r"""Implements Chebyshev polynomial effects.

This module provides the `ChebyshevEffect` class, which projects input data
onto a basis of Chebyshev polynomials of the first kind T_n.
This is optimal for modeling smooth, non-periodic global trends on finite 
intervals while minimizing Runge's phenomenon.
"""

from typing import Optional, Tuple, Union
import torch
from ._base_effects import BaseEffect
from ._cyclic import CyclicBoundaryProjection, wrap_periodic_tensor
from ._temporal_utils import eval_1d_dedup
from tam.common.utils import TORCH_DEVICE

#: <init_chebyshev>
class ChebyshevEffect(BaseEffect):
    r"""
    Implements a global trend effect using Chebyshev Polynomials.

    Standard polynomial regression is numerically unstable and suffers from 
    Runge's phenomenon (divergence at edges). Chebyshev polynomials (T_n) 
    minimize the maximum interpolation error on [-1, 1].

    Attributes:
        degree (int): The maximum polynomial degree M.
        s (int): Sobolev-like regularization order.
    """

    def __init__(
        self,
        feature_name: str,
        degree: int,
        s: int,
        lambda_p: float,
        extrapolate: str,
        cyclic: bool = False,
        cyclic_order: int = 1,
        period: Optional[Union[str, float, Tuple[float, float]]] = None,
    ):
        r"""Initializes the Chebyshev effect.

        Args:
            feature_name: Feature column name.
            degree: Maximum degree of the polynomial basis (excluding intercept).
            s: Spectral penalty order (0=Ridge, >0=Smoothness).
            lambda_p: Regularization strength.
        """
        super().__init__(feature_name, "chebyshev", lambda_p, extrapolate)
        self.degree = int(degree)
        self.s = int(s)
        if self.degree < 1:
            raise ValueError(f"The Chebyshev degree must be at least 1, not {degree}.")
        if self.s < 0:
            raise ValueError(f"The Sobolev order s of a Chebyshev effect must be 0 or more, not {s}.")
        self.cyclic = bool(cyclic)
        self.cyclic_order = int(cyclic_order)
        self.period = period
        self._cyclic_proj = (
            CyclicBoundaryProjection.chebyshev(self.degree, cyclic_order=self.cyclic_order)
            if self.cyclic
            else None
        )

    def summary_details(self) -> str:
        base = f"Deg={self.degree}, Sobolev(s={self.s})"
        return base + (f", cyclic(C^{self.cyclic_order})" if self.cyclic else "")

    def get_n_coeffs(self) -> int:
        return self._cyclic_proj.n_out if self._cyclic_proj is not None else self.degree
#: </init_chebyshev>

#: <feature_map>
    def build_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        Builds the Chebyshev design matrix via stable recurrence.
        
        Args:
            x: Input data. Must be normalized to [-1, 1].
        
        Returns:
            Design matrix of shape (..., n_samples, n_coeffs).
        """
        x_in = wrap_periodic_tensor(x, -1.0, 2.0) if self.cyclic else x

        def _eval(xv: torch.Tensor) -> torch.Tensor:
            out_shape = list(xv.shape) + [self.degree]
            phi_out = torch.empty(out_shape, dtype=torch.get_default_dtype(), device=xv.device)
            t_n_minus_1 = torch.ones_like(xv)
            t_n = xv
            phi_out[..., 0] = t_n
            for i in range(1, self.degree):
                t_next = 2 * xv * t_n - t_n_minus_1
                phi_out[..., i] = t_next
                t_n_minus_1 = t_n
                t_n = t_next
            if self._cyclic_proj is not None:
                return self._cyclic_proj.project_basis(phi_out)
            return phi_out

        return eval_1d_dedup(x_in, _eval)
#: </feature_map>

#: <penalty_matrix>
    def build_penalty_matrix(self) -> torch.Tensor:
        r"""
        Builds a diagonal spectral penalty matrix.
        P_{kk} = lambda_p * (1 + k^{2s})
        """
        # In floating point: the integers overflow int64 from degree**(2 s) > 9.2e18.
        degrees = torch.arange(1, self.degree + 1, device=TORCH_DEVICE, dtype=torch.get_default_dtype())
        diag_values = self.lambda_p * (1 + degrees**(2 * self.s))
        penalty = torch.diag(diag_values)
        if self._cyclic_proj is not None:
            return self._cyclic_proj.project_penalty(penalty)
        return penalty
#: </penalty_matrix>