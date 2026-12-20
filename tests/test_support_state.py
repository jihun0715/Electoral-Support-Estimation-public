import unittest

import torch

from src.DTs import GMM
from src.model import shares_to_state, state_to_shares, support_moments


class SupportStateTests(unittest.TestCase):
    def test_absolute_shares_round_trip_and_boundary(self):
        shares = torch.tensor([[0.48, 0.46], [0.35, 0.60]], dtype=torch.float64)
        z = shares_to_state(shares)
        expected = torch.cat((shares, 1 - shares.sum(-1, keepdim=True)), dim=-1)
        torch.testing.assert_close(state_to_shares(z), expected)
        with self.assertRaises(ValueError):
            shares_to_state(torch.tensor([[0.5, 0.5]]))

    def test_covariance_includes_between_component_variance(self):
        shares = torch.tensor([[[0.44, 0.50], [0.50, 0.44]]], dtype=torch.float64)
        scales = 1e-6 * torch.eye(2, dtype=shares.dtype).expand(1, 2, 2, 2)
        mixture = GMM(shares.new_tensor([[0.5, 0.5]]), shares_to_state(shares), scales)
        mean, cov = support_moments(mixture)
        change = shares.new_tensor([0.03, -0.03, 0.])
        torch.testing.assert_close(mean[0], shares.new_tensor([0.47, 0.47, 0.06]))
        torch.testing.assert_close(cov[0], torch.outer(change, change), rtol=1e-8, atol=1e-12)

    def test_full_covariance_and_simplex_constraint(self):
        loc = torch.tensor([[[0.1, -2.]]], dtype=torch.float64)
        weights = loc.new_ones(1, 1)
        scales = loc.new_tensor([[[[0.6, 0.], [0.4, 0.7]]]])
        mixture = GMM(weights, loc, scales)
        mean, cov = support_moments(mixture)
        refined_mean, refined_cov = support_moments(mixture, order=48)
        torch.testing.assert_close(mean, refined_mean)
        torch.testing.assert_close(cov, refined_cov)
        torch.testing.assert_close(cov.sum(-1), torch.zeros_like(mean), atol=1e-12, rtol=0)
        self.assertGreaterEqual(torch.linalg.eigvalsh(cov).min().item(), -1e-12)
        # Reflect the latent correlation while preserving both marginal variances.
        reflected = scales.clone()
        reflected[..., 1, 0] *= -1
        _, other_cov = support_moments(GMM(weights, loc, reflected))
        self.assertGreater((cov - other_cov).abs().max().item(), 1e-3)
