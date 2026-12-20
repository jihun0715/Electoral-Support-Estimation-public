"""Analytic GMM correction for a poll expressed in the state's coordinates."""

import torch
from torch import Tensor

from src.DTs import GMM


def correct_with_poll(prior: GMM, poll: Tensor, poll_covariance: Tensor) -> GMM:
    """Condition on poll = state + Gaussian noise, independently of the DT.

    The caller supplies a poll [B,D] and its positive-definite noise covariance
    [B,D,D] or shared [D,D], both in the same units and coordinates as the GMM.
    """
    batch, _, dim = prior.loc.shape
    if not prior.loc.is_floating_point() or any(
        x.dtype != prior.loc.dtype or x.device != prior.loc.device
        for x in (prior.weights, prior.scale_tril)
    ):
        raise ValueError("GMM parameters must share a floating-point dtype and device.")
    if poll.shape != (batch, dim):
        raise ValueError(f"Expected a poll in state coordinates with shape {(batch, dim)}.")
    if poll_covariance.shape not in ((dim, dim), (batch, dim, dim)):
        raise ValueError("poll_covariance must have shape [D,D] or [B,D,D].")

    # Factorizations need at least float32 even when the DT runs in mixed precision.
    dtype = torch.promote_types(prior.loc.dtype, torch.float32)
    with torch.autocast(device_type=prior.loc.device.type, enabled=False):
        means = prior.loc.to(dtype=dtype)
        scales = prior.scale_tril.to(means)
        weights = prior.weights.to(means)
        y = poll.to(means)
        noise = poll_covariance.to(means).expand(batch, dim, dim)
        if not torch.isfinite(y).all() or not torch.isfinite(noise).all():
            raise ValueError("Poll and covariance must be finite.")
        if not torch.allclose(noise, noise.mT):
            raise ValueError("poll_covariance must be symmetric.")
        noise_chol, info = torch.linalg.cholesky_ex(noise)
        if info.any():
            raise ValueError("poll_covariance must be positive definite.")
        if not torch.isfinite(weights).all() or (weights < 0).any() or (weights.sum(-1) <= 0).any():
            raise ValueError("Prior weights must be finite, nonnegative and have positive total mass.")

        covariance = scales @ scales.mT
        innovation_chol = torch.linalg.cholesky(covariance + noise[:, None])
        predictive = GMM(weights, means, innovation_chol)
        posterior_weights = predictive.component_log_joint(y).softmax(dim=-1)

        gain = torch.cholesky_solve(covariance, innovation_chol).mT
        posterior_means = means + (gain @ (y[:, None] - means).unsqueeze(-1)).squeeze(-1)
        # Joseph form keeps small posterior variances when the poll is precise.
        identity = torch.eye(dim, device=means.device, dtype=dtype)
        prior_factor = (identity - gain) @ scales
        noise_factor = gain @ noise_chol[:, None]
        posterior_cov = prior_factor @ prior_factor.mT + noise_factor @ noise_factor.mT
        posterior_chol = torch.linalg.cholesky(posterior_cov)

    return GMM(
        weights=posterior_weights.to(prior.weights),
        loc=posterior_means.to(prior.loc),
        scale_tril=posterior_chol.to(prior.scale_tril),
    )
