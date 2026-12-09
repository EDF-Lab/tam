# SPDX-FileCopyrightText: 2026 EDF (Electricité De France)
# SPDX-FileContributor: Yann Allioux
# SPDX-License-Identifier: LGPL-3.0-or-later

r"""Shared periodic wrapping and boundary-matching null-space projection for cyclic smooth bases."""

from typing import Optional
import torch


#: <cyclic_wrap>
def wrap_periodic_tensor(x: torch.Tensor, a: float, period: float) -> torch.Tensor:
    r"""Wraps ``x`` onto the half-open interval ``[a, a + period)`` via ``a + ((x - a) mod period)``."""
    p = float(period)
    if p <= 0.0:
        raise ValueError(f"Period must be strictly positive, got {period}.")
    a_f = float(a)
    u = a_f + torch.remainder(x - a_f, p)
    # Guard floating-point rounding where remainder(x - a, P) == P (e.g., negative tiny residuals).
    return torch.where(u >= a_f + p, torch.full_like(u, a_f), u)
#: </cyclic_wrap>


#: <cyclic_projection>
class CyclicBoundaryProjection:
    r"""Null-space projection enforcing ``C^r`` periodic seam continuity on a 1D basis.

    Given a boundary-matching constraint matrix :math:`C \in \mathbb{R}^{m_c \times K}` such that
    :math:`C \theta = 0` enforces :math:`\Phi^{(q)}(1) \theta = \Phi^{(q)}(-1) \theta` for
    :math:`q = 0, \dots, r`, computes an orthonormal basis :math:`Z \in \mathbb{R}^{K \times (K - m_c)}`
    for :math:`\ker(C)` via ``float64`` SVD so that :math:`\tilde{\Phi}(u) = \Phi(u) Z` and
    :math:`\tilde{S} = Z^\top S Z`.
    """

    def __init__(self, constraint_matrix: torch.Tensor):
        c_f64 = constraint_matrix.detach().to(device="cpu", dtype=torch.float64)
        if c_f64.dim() != 2:
            raise ValueError(f"Constraint matrix must be 2D, got shape {tuple(c_f64.shape)}.")
        n_constraints, n_in = int(c_f64.shape[0]), int(c_f64.shape[1])
        if n_in < n_constraints + 2:
            raise ValueError(
                f"Cyclic basis requires at least {n_constraints + 2} basis functions for "
                f"{n_constraints} boundary constraints, got {n_in}."
            )
        _, svals, vh = torch.linalg.svd(c_f64, full_matrices=True)
        tol = 1e-12 * max(float(svals.max().item()) if svals.numel() > 0 else 1.0, 1.0)
        rank = int((svals > tol).sum().item())
        self.n_in: int = n_in
        self.n_constraints: int = rank
        self.n_out: int = n_in - rank
        self._z_cpu: torch.Tensor = vh[rank:].T.contiguous()
        self._z_cache: dict = {(torch.device("cpu"), torch.float64): self._z_cpu}

    def get_basis(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (device, dtype)
        cached = self._z_cache.get(key)
        if cached is None or cached.device != device or cached.dtype != dtype:
            cached = self._z_cpu.to(device=device, dtype=dtype)
            self._z_cache[key] = cached
        return cached

    def project_basis(self, phi: torch.Tensor) -> torch.Tensor:
        r"""Projects raw basis evaluations ``(..., K)`` onto ``(..., K - m_c)``."""
        z = self.get_basis(phi.device, phi.dtype)
        return phi @ z

    def project_penalty(self, penalty: torch.Tensor) -> torch.Tensor:
        r"""Projects penalty matrix ``(K, K)`` onto ``(K - m_c, K - m_c)`` as ``Z^T S Z``."""
        z = self.get_basis(penalty.device, penalty.dtype)
        projected = z.T @ penalty @ z
        return 0.5 * (projected + projected.T)

    @classmethod
    def chebyshev(cls, degree: int, cyclic_order: int = 1) -> "CyclicBoundaryProjection":
        r"""Builds the exact boundary-matching constraint matrix for Chebyshev polynomials ``T_1 .. T_degree``."""
        order = int(cyclic_order)
        if order not in (0, 1, 2):
            raise ValueError(f"cyclic_order must be 0, 1, or 2; got {cyclic_order}.")
        deg = int(degree)
        n_constraints = order + 1
        if deg < n_constraints + 2:
            raise ValueError(
                f"Cyclic Chebyshev of C^{order} requires degree >= {n_constraints + 2}, got {deg}."
            )
        n = torch.arange(1, deg + 1, dtype=torch.float64)
        rows = [1.0 - ((-1.0) ** n)]  # T_n(1) - T_n(-1)
        if order >= 1:
            rows.append((n ** 2) * (1.0 - ((-1.0) ** (n - 1))))  # T_n'(1) - T_n'(-1)
        if order >= 2:
            rows.append(((n ** 2) * ((n ** 2) - 1.0) / 3.0) * (1.0 - ((-1.0) ** n)))  # T_n''(1) - T_n''(-1)
        return cls(torch.stack(rows, dim=0))
#: </cyclic_projection>
