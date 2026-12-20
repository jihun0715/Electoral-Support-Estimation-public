"""Behavioral checks for the distribution transformer, without training data."""

import unittest

import torch
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal

from src.DTs import DistributionTransformer, GMM


class DistributionTransformerTests(unittest.TestCase):
    batch_size = 2
    state_dim = 3
    num_components = 3
    observation_dims = {"news": 4, "economy": 2}

    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(17)
        self.model = self.make_model().eval()
        self.prior = self.make_prior()
        self.observations = {
            "news": torch.randn(self.batch_size, 4, 4),
            "economy": torch.randn(self.batch_size, 2, 2),
        }

    def make_model(self, *, num_components=None, prior_param_dim=None):
        return DistributionTransformer(
            state_dim=self.state_dim,
            observation_dims=self.observation_dims,
            num_components=(
                self.num_components if num_components is None else num_components
            ),
            d_model=16,
            nhead=4,
            num_layers=1,
            dim_feedforward=32,
            dropout=0.0,
            hidden_dim=24,
            prior_param_dim=prior_param_dim,
        )

    def make_prior(self, *, num_components=None, requires_grad=False):
        k = self.num_components if num_components is None else num_components
        logits = torch.randn(self.batch_size, k)
        loc = torch.randn(self.batch_size, k, self.state_dim)
        raw = torch.randn(self.batch_size, k, self.state_dim, self.state_dim)
        scale = torch.tril(raw, diagonal=-1) * 0.2
        scale = scale + torch.diag_embed(
            torch.rand(self.batch_size, k, self.state_dim) + 0.5
        )
        return GMM(
            weights=logits.softmax(-1).detach().requires_grad_(requires_grad),
            loc=loc.requires_grad_(requires_grad),
            scale_tril=scale.requires_grad_(requires_grad),
        )

    def assert_gmm_valid(self, gmm, k=None):
        k = self.num_components if k is None else k
        self.assertEqual(gmm.weights.shape, (self.batch_size, k))
        self.assertEqual(gmm.loc.shape, (self.batch_size, k, self.state_dim))
        self.assertEqual(
            gmm.scale_tril.shape,
            (self.batch_size, k, self.state_dim, self.state_dim),
        )
        for value in (gmm.weights, gmm.loc, gmm.scale_tril):
            self.assertTrue(torch.isfinite(value).all().item())
        self.assertTrue((gmm.weights > 0).all().item())
        torch.testing.assert_close(
            gmm.weights.sum(-1), torch.ones(self.batch_size)
        )
        torch.testing.assert_close(gmm.scale_tril, torch.tril(gmm.scale_tril))
        self.assertTrue(
            (gmm.scale_tril.diagonal(dim1=-2, dim2=-1) > 0).all().item()
        )
        covariance = gmm.scale_tril @ gmm.scale_tril.transpose(-1, -2)
        self.assertTrue((torch.linalg.eigvalsh(covariance) > 0).all().item())
        # A full-covariance head must expose correlations, not only diagonals.
        self.assertGreater(
            torch.tril(gmm.scale_tril, diagonal=-1).abs().max().item(), 1e-7
        )
        state = torch.linspace(-0.7, 0.8, self.batch_size * self.state_dim)
        state = state.reshape(self.batch_size, self.state_dim)
        expected = MixtureSameFamily(
            Categorical(probs=gmm.weights),
            MultivariateNormal(gmm.loc, scale_tril=gmm.scale_tril),
        ).log_prob(state)
        self.assertEqual(gmm.log_prob(state).shape, (self.batch_size,))
        torch.testing.assert_close(gmm.log_prob(state), expected)

    @staticmethod
    def output_vector(gmm):
        return torch.cat(
            [value.flatten() for value in (gmm.weights, gmm.loc, gmm.scale_tril)]
        )

    def assert_gmm_close(self, actual, expected):
        for field in ("weights", "loc", "scale_tril"):
            torch.testing.assert_close(
                getattr(actual, field),
                getattr(expected, field),
                atol=2e-6,
                rtol=2e-5,
            )

    def test_normalized_weights_full_covariance_and_log_probability(self):
        reconstruction, posterior = self.model(self.prior, self.observations)
        self.assert_gmm_valid(reconstruction)
        self.assert_gmm_valid(posterior)
        self.assertTrue(reconstruction.loc.requires_grad)
        self.assertTrue(posterior.loc.requires_grad)

    def test_prior_component_permutation_equivariance(self):
        permutation = torch.tensor([2, 0, 1])
        reordered = GMM(
            weights=self.prior.weights[:, permutation],
            loc=self.prior.loc[:, permutation],
            scale_tril=self.prior.scale_tril[:, permutation],
        )
        expected_outputs = self.model(self.prior, self.observations)
        actual_outputs = self.model(reordered, self.observations)
        state = torch.randn(self.batch_size, self.state_dim)
        for expected, actual in zip(expected_outputs, actual_outputs):
            with self.subTest(output="reconstruction or posterior"):
                expected_reordered = GMM(
                    weights=expected.weights[:, permutation],
                    loc=expected.loc[:, permutation],
                    scale_tril=expected.scale_tril[:, permutation],
                )
                self.assert_gmm_close(actual, expected_reordered)
                torch.testing.assert_close(
                    actual.log_prob(state), expected.log_prob(state),
                    atol=2e-6, rtol=2e-5,
                )

    def test_observation_dictionary_and_token_order_invariance(self):
        reordered = {
            "economy": self.observations["economy"].flip(1),
            "news": self.observations["news"][:, [3, 1, 0, 2]],
        }
        for original, changed in zip(
            self.model(self.prior, self.observations),
            self.model(self.prior, reordered),
        ):
            self.assert_gmm_close(original, changed)

    def test_prior_and_each_observation_modality_condition_outputs(self):
        baseline_reconstruction, baseline_posterior = self.model(
            self.prior, self.observations
        )
        changed_prior = GMM(
            weights=self.prior.weights,
            loc=self.prior.loc + torch.tensor([1.5, -0.7, 0.2]),
            scale_tril=self.prior.scale_tril,
        )
        changed_reconstruction, changed_posterior = self.model(
            changed_prior, self.observations
        )
        for baseline, changed in (
            (baseline_reconstruction, changed_reconstruction),
            (baseline_posterior, changed_posterior),
        ):
            self.assertGreater(
                (self.output_vector(baseline) - self.output_vector(changed))
                .abs().max().item(),
                1e-6,
            )
        for modality in self.observation_dims:
            with self.subTest(modality=modality):
                observations = dict(self.observations)
                observations[modality] = observations[modality] + 3.0
                reconstruction, posterior = self.model(self.prior, observations)
                self.assert_gmm_close(reconstruction, baseline_reconstruction)
                self.assertGreater(
                    (self.output_vector(posterior)
                     - self.output_vector(baseline_posterior)).abs().max().item(),
                    1e-6,
                )

    def test_nll_backpropagates_to_model_prior_and_observations(self):
        optimizer = torch.optim.SGD(self.model.parameters(), lr=1e-3)
        prior = self.make_prior(requires_grad=True)
        observations = {
            key: value.detach().requires_grad_()
            for key, value in self.observations.items()
        }
        reconstruction, posterior = self.model(prior, observations)
        state = torch.tensor([[0.4, -0.2, 0.8], [-0.7, 0.3, 0.1]])
        loss = -posterior.log_prob(state).mean()
        loss = loss - 0.1 * reconstruction.log_prob(state).mean()
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        model_grads = [
            parameter.grad for parameter in self.model.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(model_grads)
        self.assertTrue(all(torch.isfinite(grad).all().item() for grad in model_grads))
        self.assertGreater(sum(grad.abs().sum().item() for grad in model_grads), 0)
        for name, value in {
            "prior.weights": prior.weights,
            "prior.loc": prior.loc,
            "prior.scale_tril": prior.scale_tril,
            **observations,
        }.items():
            with self.subTest(input=name):
                self.assertIsNotNone(value.grad)
                self.assertTrue(torch.isfinite(value.grad).all().item())
                self.assertGreater(value.grad.abs().sum().item(), 0)
        trained_parameter = max(
            (p for p in self.model.parameters() if p.grad is not None),
            key=lambda p: p.grad.abs().max().item(),
        )
        previous_value = trained_parameter.detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(trained_parameter.detach(), previous_value))

    def test_parametric_prior_and_recursive_gmm_update(self):
        model = self.make_model(prior_param_dim=5).eval()
        prior_parameters = torch.randn(self.batch_size, 5, requires_grad=True)
        reconstruction, posterior = model(prior_parameters, self.observations)
        self.assert_gmm_valid(reconstruction)
        self.assert_gmm_valid(posterior)
        loss = -posterior.log_prob(torch.zeros(self.batch_size, self.state_dim)).mean()
        loss.backward()
        self.assertIsNotNone(prior_parameters.grad)
        self.assertTrue(torch.isfinite(prior_parameters.grad).all().item())
        self.assertGreater(prior_parameters.grad.abs().sum().item(), 0)
        next_observations = {
            name: value + 0.75 for name, value in self.observations.items()
        }
        next_reconstruction, next_posterior = model(posterior, next_observations)
        self.assert_gmm_valid(next_reconstruction)
        self.assert_gmm_valid(next_posterior)

    def test_reconstruction_loss_fits_a_fixed_prior_without_breaking_the_posterior_graph(self):
        prior = self.make_prior(requires_grad=True)
        reconstructed, posterior = self.model(prior, self.observations, detach_reconstruction_input=True)
        (-reconstructed.log_prob(prior.sample()).mean()).backward()
        self.assertIsNone(prior.loc.grad)
        embedding = self.model.component_embedding
        for layer in (embedding.encoder[0], embedding.decoder[-1]):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.model.conditional_transformer.parameters()))
        posterior.loc.sum().backward()
        self.assertGreater(prior.loc.grad.abs().sum().item(), 0)

    def test_single_component_is_finite(self):
        model = self.make_model(num_components=1).eval()
        for output in model(self.make_prior(num_components=1), self.observations):
            self.assert_gmm_valid(output, k=1)
            torch.testing.assert_close(output.weights, torch.ones(self.batch_size, 1))


if __name__ == "__main__":
    unittest.main()
