"""Batched mixtures of full-covariance Gaussians used by the DT."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal


@dataclass(frozen=True)
class GMM:
    """Weights [B,K], means [B,K,D], lower Cholesky factors [B,K,D,D].

    Weights are probabilities that sum to one on the component axis.
    The scale matrices are triangular factors, so covariance is L @ L.mT.
    """

    weights: Tensor
    loc: Tensor
    scale_tril: Tensor

    def __post_init__(self) -> None:
        if self.loc.ndim != 3 or self.weights.shape != self.loc.shape[:2]:
            raise ValueError("Expected loc [B,K,D] and weights [B,K]")
        if self.scale_tril.shape != (*self.loc.shape, self.loc.size(-1)):
            raise ValueError("Expected scale_tril [B,K,D,D]")

    def detach(self) -> "GMM":
        return GMM(self.weights.detach(), self.loc.detach(), self.scale_tril.detach())

    def distribution(self) -> MixtureSameFamily:
        return MixtureSameFamily(
            Categorical(probs=self.weights),
            MultivariateNormal(self.loc, scale_tril=self.scale_tril),
        )

    def log_prob(self, state: Tensor) -> Tensor:
        """Evaluate the joint state density, summing across mixture components."""
        return torch.logsumexp(self.component_log_joint(state), dim=-1)

    def component_log_joint(self, state: Tensor) -> Tensor:
        """Log w_k + log p(state|k), preserving exact zero component mass."""
        if (not torch.isfinite(self.weights).all() or (self.weights < 0).any()
                or (self.weights.sum(-1) <= 0).any()):
            raise ValueError("Mixture weights must be finite, nonnegative and have positive mass.")
        positive = self.weights > 0
        log_weights = self.weights.masked_fill(~positive, 1).log().masked_fill(~positive, -torch.inf)
        log_weights = log_weights - self.weights.sum(-1, keepdim=True).log()
        density = MultivariateNormal(self.loc, scale_tril=self.scale_tril)
        return log_weights + density.log_prob(state.unsqueeze(-2))

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        return self.distribution().sample(sample_shape)
