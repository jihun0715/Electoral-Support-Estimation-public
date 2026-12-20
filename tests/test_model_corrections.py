"""Offline checks for the two GMM correction paths."""

import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.distributions import MultivariateNormal

from src.DTs import GMM
from src.model import ElectoralSupportModel, correct_with_poll


class NumericTextEncoder(nn.Module):
    """Make the selected article observable without loading a checkpoint."""

    def __init__(self, config):
        super().__init__()
        self.width = config.embedding_dim

    def forward(self, texts):
        return torch.tensor([float(t) for t in texts])[:, None].expand(-1, self.width)


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "observation": {"encoder_name": "Qwen/Qwen3-Embedding-0.6B", "embedding_dim": 64,
                            "max_length": 128, "include_claims": False},
            "model": {"state_dim": 2, "num_components": 4, "d_model": 16, "nhead": 2,
                      "num_layers": 1, "dim_feedforward": 32, "dropout": 0., "hidden_dim": 16},
        }

    def test_daily_sampling_and_feature_selection(self):
        config = self.config
        days = [["1", "2"], []]
        economy = {name: torch.full((2,), value) for value, name in enumerate(
            ("unemployment_pct", "cpi_yoy_pct", "gasoline_cpi_yoy_pct", "treasury_10y_pct"), 1
        )}
        economy["claims_4wk_change_pct"] = torch.full((2,), float("nan"))
        with patch("src.model.pipeline.FrozenQwenEncoder", NumericTextEncoder):
            model = ElectoralSupportModel(config).eval()
            obs = model.encode_observation([["1"], []], economy)
            self.assertEqual(obs.shape, (2, 1, 68))
            self.assertEqual(model.dts.observation_dims, {"measurement": 68})
            torch.testing.assert_close(obs[:, 0, 0], torch.tensor([1., 0.]))
            torch.testing.assert_close(obs[:, 0, 64:], torch.tensor([[1., 2., 3., 4.]]).expand(2, -1))
            model.train()
            rng = torch.Generator().manual_seed(17)
            draws = {model.encode_observation(days, economy, generator=rng)[0, 0, 0].item()
                     for _ in range(20)}
            self.assertEqual(draws, {1., 2.})
            config["observation"]["include_claims"] = True
            enabled = ElectoralSupportModel(config)
            with self.assertRaisesRegex(ValueError, "claims_4wk_change_pct"):
                enabled.encode_observation(days, economy)
            economy["claims_4wk_change_pct"] = torch.tensor([-2., 3.])
            obs = enabled.encode_observation(days, economy)
            self.assertEqual(enabled.dts.observation_dims, {"measurement": 69})
            torch.testing.assert_close(obs[:, 0, -1], economy["claims_4wk_change_pct"])

    def test_serial_news_aggregation_produces_one_daily_observation(self):
        days = [["1", "  ", "9", "2"], [], ["4", "6"]]
        cases = (
            ("article_mean", ["1", "9", "2", "4", "6"], [4., 0., 5.]),
            ("daily_document", ["1\n\n9\n\n2", "4\n\n6"], [192., 0., 46.]),
        )
        prior = GMM(torch.full((3, 4), 0.25), torch.zeros(3, 4, 2),
                    torch.eye(2).expand(3, 4, 2, 2))

        def encode(texts):
            text, = texts  # Each encoder call must contain exactly one input.
            return torch.full((1, 64), float(text.replace("\n\n", "")))

        for mode, expected_calls, expected_values in cases:
            with self.subTest(mode=mode), patch("src.model.pipeline.FrozenQwenEncoder", NumericTextEncoder):
                self.config["observation"]["news_aggregation"] = mode
                model = ElectoralSupportModel(self.config).eval()
                economy = {name: torch.arange(3.) for name in model.observation_config.economic_columns}
                with patch.object(model.text_encoder, "forward", side_effect=encode) as encoder, \
                     patch.object(model.dts, "forward", wraps=model.dts.forward) as update:
                    model.correct_with_news(prior, days, economy)
                self.assertEqual([call.args[0] for call in encoder.call_args_list],
                                 [[text] for text in expected_calls])
                update.assert_called_once()
                obs = update.call_args.args[1]["measurement"]
                self.assertEqual(obs.shape, (3, 1, 68))
                torch.testing.assert_close(obs[:, 0, :64], torch.tensor(expected_values)[:, None].expand(-1, 64))
                torch.testing.assert_close(obs[:, 0, 64:], torch.arange(3.)[:, None].expand(-1, 4))

    def test_raw_article_lists_are_capped_before_encoding_in_both_modes(self):
        day = [str(i) for i in range(20)] + [" "]
        selections = []

        def encode(texts):
            document, = texts
            return torch.full((1, 64), float(sum(map(int, document.split("\n\n")))))

        for mode in ("article_mean", "daily_document"):
            self.config["observation"].update(news_aggregation=mode, max_articles_per_day=4)
            with patch("src.model.pipeline.FrozenQwenEncoder", NumericTextEncoder):
                model = ElectoralSupportModel(self.config)
            economy = {name: torch.zeros(1) for name in model.observation_config.economic_columns}
            with patch.object(model.text_encoder, "forward", side_effect=encode) as encoder:
                obs = model.encode_observation([day], economy, generator=torch.Generator().manual_seed(23))
            documents = [call.args[0][0] for call in encoder.call_args_list]
            self.assertEqual(len(documents), 4 if mode == "article_mean" else 1)
            selected = [int(t) for doc in documents for t in doc.split("\n\n")]
            self.assertEqual(len(selected), 4)
            self.assertEqual(selected, sorted(set(selected)))
            self.assertEqual(obs[0, 0, 0].item(), sum(selected) / len(documents))
            selections.append(selected)
        self.assertEqual(*selections)

    def test_invalid_article_cap_is_rejected(self):
        for limit in (0, -1, True, 2.5):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "max_articles_per_day"):
                self.config["observation"]["max_articles_per_day"] = limit
                ElectoralSupportModel(self.config)

    def test_poll_correction_matches_bayes_density_with_correlated_noise(self):
        prior = GMM(
            torch.tensor([[0.4, 0.6]], dtype=torch.float64),
            torch.tensor([[[-2., 1.], [2., 0.]]], dtype=torch.float64),
            torch.tensor([[[[1., 0.], [0.3, 0.7]], [[1.3, 0.], [-0.4, 0.8]]]], dtype=torch.float64),
        )
        poll = torch.tensor([[1.8, 0.1]], dtype=torch.float64)
        noise = torch.tensor([[0.5, 0.2], [0.2, 0.4]], dtype=torch.float64)
        posterior = correct_with_poll(prior, poll, noise)
        self.assertGreater(posterior.weights[0, 1].item(), prior.weights[0, 1].item())
        points = torch.tensor([[[-2., 1.]], [[0., 0.]], [[2., 0.]], [[1., 1.]]], dtype=torch.float64)
        # log p(x|y) - log p(x) - log p(y|x) must be constant across x.
        log_likelihood = MultivariateNormal(poll, noise).log_prob(points)
        difference = posterior.log_prob(points) - prior.log_prob(points) - log_likelihood
        torch.testing.assert_close(difference, difference[:1].expand_as(difference))
