"""US support in additive log-ratio coordinates, with Republicans as the reference."""

from functools import lru_cache

import torch
from torch import Tensor

from src.DTs import GMM


def shares_to_state(dem_rep: Tensor) -> Tensor:
    """Convert [..., 2] absolute Democratic and Republican shares (fractions) to z."""
    if dem_rep.shape[-1:] != (2,) or not dem_rep.is_floating_point():
        raise ValueError("Expected floating-point [D, R] fractions on the last axis.")
    dem, rep = dem_rep.unbind(-1)
    other = 1 - dem_rep.sum(-1)
    if not torch.isfinite(dem_rep).all() or (dem_rep <= 0).any() or (other <= 0).any():
        raise ValueError("Finite log-ratios require D > 0, R > 0 and D + R < 1.")
    return torch.stack((dem.log() - rep.log(), other.log() - rep.log()), dim=-1)


def state_to_shares(z: Tensor) -> Tensor:
    """Convert [..., 2] log-ratios to [..., 3] shares in D, R, O order."""
    if z.shape[-1:] != (2,) or not z.is_floating_point():
        raise ValueError("Expected floating-point [log(D/R), log(O/R)] on the last axis.")
    dem, other = z.unbind(-1)
    logits = torch.stack((dem, torch.zeros_like(dem), other), dim=-1)
    return logits.softmax(dim=-1)


@lru_cache(maxsize=8)
@torch.inference_mode(False)
def _normal_grid(order: int) -> tuple[Tensor, Tensor]:
    # Golub-Welsch rule for N(0,1). The weights already sum to one.
    off_diag = torch.arange(1, order, device="cpu", dtype=torch.float64).sqrt()
    upper = torch.diag(off_diag, diagonal=1)
    nodes, vectors = torch.linalg.eigh(upper + upper.mT)
    weights = vectors[0].square()
    return torch.cartesian_prod(nodes, nodes), torch.outer(weights, weights).flatten()


def mean_two_party_share(state: GMM) -> Tensor:
    """Expected Democratic fraction of the two-party vote for each batch item."""
    # D / (D + R) = sigmoid(log(D/R)), the first ALR coordinate.
    nodes, weights = _normal_grid(24)
    loc = state.loc[..., 0].to(dtype=torch.promote_types(state.loc.dtype, torch.float32))
    std = state.scale_tril[..., 0, 0].to(loc)
    z = loc.unsqueeze(-1) + std.unsqueeze(-1) * nodes[:, 0].to(loc)
    per_component = (z.sigmoid() * weights.to(loc)).sum(-1)
    mass = state.weights.to(loc)
    return (mass * per_component).sum(-1) / mass.sum(-1)


def support_moments(state: GMM, *, order: int = 24) -> tuple[Tensor, Tensor]:
    """Integrate share means [B,3] and covariances [B,3,3] in fraction units.

    Uses order² Gauss-Hermite nodes per component. Increase order to check
    convergence for unusually broad components. Covariance includes both
    within-component variation and differences between component means.
    """
    if state.loc.shape[-1] != 2 or not state.loc.is_floating_point():
        raise ValueError("Expected a GMM in the two electoral log-ratio coordinates.")
    if type(order) is not int or order < 2:
        raise ValueError("order must be an integer >= 2.")
    nodes, node_weights = _normal_grid(order)
    with torch.autocast(device_type=state.loc.device.type, enabled=False):
        loc = state.loc.to(dtype=torch.promote_types(state.loc.dtype, torch.float32))
        mass = state.weights.to(loc)
        if not torch.isfinite(mass).all() or (mass < 0).any() or (mass.sum(-1) <= 0).any():
            raise ValueError("Each GMM must have finite nonnegative weights and positive total mass.")
        mass = mass / mass.sum(-1, keepdim=True)
        node_weights = node_weights.to(loc)[:, None]
        z = loc.unsqueeze(-2) + nodes.to(loc) @ state.scale_tril.to(loc).mT
        shares = state_to_shares(z)
        component_mean = (node_weights * shares).sum(-2)
        centered = shares - component_mean.unsqueeze(-2)
        within = centered.mT @ (node_weights * centered)
        mean = (mass.unsqueeze(-1) * component_mean).sum(1)
        offset = (component_mean - mean.unsqueeze(1)).unsqueeze(-1)
        covariance = (mass[..., None, None] * (within + offset @ offset.mT)).sum(1)
    return mean, covariance
