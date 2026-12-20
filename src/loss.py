"""Per-observation mixture NLLs in the electoral state's log-ratio coordinates."""

import math
from statistics import NormalDist

import torch
from torch import Tensor

from src.DTs import GMM
from src.model.state import shares_to_state


def poll_observation(shares: Tensor, *, moe95_pp: float, boundary_other_pct: float) -> tuple[Tensor, Tensor]:
    """Convert [B,2] D/R fractions and a maximum 95% MoE in pp to (y_z, R_z)."""
    if not math.isfinite(moe95_pp) or not 0 < moe95_pp < 100:
        raise ValueError("poll_moe95_pp must be a positive 95% maximum margin in percentage points.")
    if not 0 < boundary_other_pct < 100:
        raise ValueError("boundary_other_pct must be strictly between 0 and 100.")
    if shares.ndim != 2 or shares.size(-1) != 2 or not shares.is_floating_point():
        raise ValueError("Expected a batch of [D, R] fractions.")
    dtype = shares.dtype
    shares = shares.double()
    total = shares.sum(-1, keepdim=True)
    # The archive reports rounded percentages; allow the precision of the input dtype.
    tol = 2 * torch.finfo(dtype).eps
    if not torch.isfinite(shares).all() or (shares <= 0).any() or (total > 1 + tol).any():
        raise ValueError("Invalid poll shares.")
    shares = torch.where((total - 1).abs() <= tol,
                         shares / total * (1 - boundary_other_pct / 100), shares)
    dem, rep = shares.unbind(-1)
    other = 1 - shares.sum(-1)
    n_eff = (NormalDist().inv_cdf(0.975) / (2 * moe95_pp / 100)) ** 2
    # Delta method for a single multinomial sample, using R as the ALR reference.
    shared = 1 / rep
    row1 = torch.stack((1 / dem + shared, shared), dim=-1)
    row2 = torch.stack((shared, 1 / other + shared), dim=-1)
    noise = torch.stack((row1, row2), dim=-2) / n_eff
    return shares_to_state(shares).to(dtype=dtype), noise.to(dtype=dtype)


def poll_nll(state: GMM, poll: Tensor, noise: Tensor) -> Tensor:
    """One pre-correction loss per observation, marginalizing its additive Gaussian error."""
    batch, _, dim = state.loc.shape
    if poll.shape != (batch, dim) or noise.shape not in ((dim, dim), (batch, dim, dim)):
        raise ValueError("Expected poll [B,D] and noise covariance [D,D] or [B,D,D].")
    with torch.autocast(device_type=state.loc.device.type, enabled=False):
        loc = state.loc.to(dtype=torch.promote_types(state.loc.dtype, torch.float32))
        scale = state.scale_tril.to(loc)
        noise = noise.to(loc).expand(loc.size(0), loc.size(-1), loc.size(-1))
        predictive_scale = torch.linalg.cholesky(scale @ scale.mT + noise[:, None])
        predictive = GMM(state.weights.to(loc), loc, predictive_scale)
        return -predictive.log_prob(poll.to(loc))


def outcome_nll(state: GMM, outcome_z: Tensor) -> Tensor:
    """One direct latent-state NLL per election, with no measurement covariance."""
    if outcome_z.shape != (state.loc.size(0), state.loc.size(-1)):
        raise ValueError("Expected one ground-truth state per election, shape [B,D].")
    return -state.log_prob(outcome_z)
