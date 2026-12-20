import json
import tempfile
import unittest
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from torch import nn

from src.DTs import GMM
from src.data.elections import Election
from src.filtering import FilterSettings, run_batch
from src.model import ElectoralSupportModel
from src.model.pipeline import NewsFilterConfig
from src.runtime import read_yaml
from src.test import evaluate
from src.train import train


class StubNewsEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.width = config.embedding_dim
        self.calls = []

    def forward(self, texts):
        self.calls.extend(texts)
        vectors = torch.zeros(len(texts), self.width)
        for i, text in enumerate(texts):
            if text == "edge":
                vectors[i, 1] = 1
            else:
                vectors[i, 0] = -1 if "drop" in text else 1
                if "keep" in text:
                    vectors[i, 1] = (ord(text[-1]) - ord("A") + 1) / 10
        return nn.functional.normalize(vectors)


def model_for(mode, *, enabled=True, threshold=0.5, limit=2, news_dim=None, components=2):
    return ElectoralSupportModel(dict(
        news_filter=dict(enabled=enabled, prompt="topic", threshold=threshold),
        observation=dict(encoder_name="Qwen/Qwen3-Embedding-0.6B", embedding_dim=32,
                         max_length=128, include_claims=False, news_aggregation=mode, max_articles_per_day=limit),
        model=dict(state_dim=2, num_components=components, d_model=8, nhead=2, news_embedding_dim=news_dim,
                   num_layers=1, dim_feedforward=16, hidden_dim=8, dropout=0.)))


class NewsFilterTests(unittest.TestCase):
    @patch("src.model.pipeline.FrozenQwenEncoder", StubNewsEncoder)
    def test_news_head_reconstructs_the_actual_observation_in_one_pass(self):
        for k, mode in ((1, "article_mean"), (3, "daily_document"), (2, "random_article")):
            with self.subTest(k=k, mode=mode):
                model = model_for(mode, news_dim=32, components=k)
                prior = GMM(torch.full((2, k), 1 / k), torch.randn(2, k, 2), torch.eye(2).expand(2, k, 2, 2))
                economy = {key: torch.ones(2) for key in model.observation_config.economic_columns}
                tokens, predictions = [], []
                model.dts.conditional_transformer.register_forward_hook(lambda m, xs, h: tokens.append(h))
                head = model.dts.component_embedding.news_decoder
                head.register_forward_hook(lambda m, xs, y: predictions.append((xs[0], y)))
                with patch.object(model.dts, "forward", wraps=model.dts.forward) as update:
                    _, _, losses = model(prior, [["drop"], ["keep A", "keep B"]], economy,
                                         reconstruct_news=True, generator=torch.Generator().manual_seed(0))
                self.assertEqual(set(losses), {1})
                self.assertEqual(len(tokens), 1)
                self.assertEqual(len(predictions), 1)
                pooled, prediction = predictions[0]
                torch.testing.assert_close(pooled, tokens[0][1:].mean(1))
                actual = update.call_args.args[1]["measurement"][1:, 0, :32]
                torch.testing.assert_close(losses[1], (1 - nn.functional.cosine_similarity(prediction, actual))[0])
                expected_calls = {"article_mean": 4, "daily_document": 5, "random_article": 3}
                self.assertEqual(len(model.text_encoder.calls), expected_calls[mode])
                losses[1].backward()
                self.assertGreater(head[-1].weight.grad.abs().sum().item(), 0)
                self.assertGreater(model.dts.observation_embeddings["measurement"][0].weight.grad.abs().sum().item(), 0)
                self.assertIsNone(model.dts.component_embedding.decoder[-1].weight.grad)

    @patch("src.model.pipeline.FrozenQwenEncoder", StubNewsEncoder)
    def test_news_only_windows_skip_missing_news_and_evaluation(self):
        model = model_for("article_mean", news_dim=32)
        e = Election(2004, list("abcde"), torch.ones(5, 4), [["drop"], ["keep A"], [], ["drop"], ["keep C"]],
                     {}, (.47, .48), (.48, .47))
        cfg = FilterSettings(3., .5, [.15, .50], 1., 0., "fixed_steps", 2, prior_weight=0.)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
        losses = []

        def record(model, inputs, outputs):
            losses.extend(v.item() for v in outputs[2].values())

        hook = model.register_forward_hook(record)
        with patch.object(optimizer, "step", wraps=optimizer.step) as step:
            score, = run_batch(model, [e], cfg, optimizer=optimizer)
        hook.remove()
        self.assertEqual(len(losses), 2)
        self.assertEqual(step.call_count, 2)
        self.assertAlmostEqual(score.objective(cfg), .01 * (2 * losses[0] + losses[1]) / 5)
        head = model.dts.component_embedding.news_decoder
        with patch.object(head, "forward", side_effect=AssertionError("unexpected news decode")):
            run_batch(model, [e], cfg)
            run_batch(model, [e], replace(cfg, news_weight=0.), optimizer=optimizer)

    @patch("src.model.pipeline.FrozenQwenEncoder", StubNewsEncoder)
    def test_only_the_prompt_survives_between_days(self):
        model = model_for("article_mean", threshold=0., limit=3)
        texts = ["keep A", "edge", "drop", " "]
        for _ in range(2):
            news = model._news_for_day(texts, None)
            keep = torch.tensor([1., .1]) / (1.01 ** .5)
            torch.testing.assert_close(news[:2], (keep + torch.tensor([0., 1.])) / 2)
        self.assertEqual(Counter(model.text_encoder.calls), {"topic": 1, "keep A": 2, "edge": 2, "drop": 2})

        for kwargs in ({"enabled": "false"}, {"enabled": True, "prompt": "  "},
                       {"threshold": True}, {"threshold": 1.01}, {"threshold": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                NewsFilterConfig(**kwargs)

    @patch("src.model.pipeline.FrozenQwenEncoder", StubNewsEncoder)
    def test_screening_stops_at_the_nth_match_in_each_mode(self):
        candidates = ["unused", "keep A", "drop middle", "unused too", "keep B", "keep C", "drop first", " "]
        # Seed 19 visits nonblank indices 6, 5, 2, 1, 4, 0, 3.
        for mode in ("article_mean", "daily_document", "random_article"):
            with self.subTest(mode=mode):
                model = model_for(mode)
                actual = model._news_for_day(candidates, torch.Generator().manual_seed(19))
                calls = ["topic", "drop first", "keep C"]
                accepted = ["keep C"]
                if mode != "random_article":
                    calls += ["drop middle", "keep A"]
                    accepted = ["keep A", "keep C"]  # Source order for the joined document.
                if mode == "daily_document":
                    calls.append("\n\n".join(accepted))
                self.assertEqual(model.text_encoder.calls, calls)
                unfiltered = model_for(mode, enabled=False)
                torch.testing.assert_close(actual, unfiltered._news_for_day(accepted, None))
                economy = {key: torch.ones(1) for key in model.observation_config.economic_columns}
                obs = model.encode_observation([["drop", " "]], economy)
                torch.testing.assert_close(obs[0, 0, :32], torch.zeros(32))
                torch.testing.assert_close(obs[0, 0, 32:], torch.ones(4))

    def test_training_validation_and_test_screen_at_the_daily_step(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        rule = dict(enabled=True, prompt="custom topic", threshold=.75)
        sampled = defaultdict(list)

        def observe(model, scenarios, *args, **kwargs):
            scenario, = scenarios
            calls = model.text_encoder.calls
            year = scenario.year
            if year not in sampled:
                self.assertFalse(any(str(year) in text for text in calls))
            start = len(calls)
            report = kwargs["report_day"]

            def report_day(y, day, n, state):
                if day == scenario.dates[0]:
                    self.assertFalse(any(scenario.dates[1] in text for text in calls[start:]))
                report(y, day, n, state)

            result = run_batch(model, scenarios, *args, **{**kwargs, "report_day": report_day})
            self.assertFalse(any(scenario.dates[-1] in text for text in calls[start:]))
            sampled[year].append([text for text in calls[start:] if "\n\n" in text])
            self.assertEqual(calls.count(rule["prompt"]), 1)
            return result

        with tempfile.TemporaryDirectory() as tmp, patch("src.model.pipeline.FrozenQwenEncoder", StubNewsEncoder), \
             patch("src.train.run_batch", side_effect=observe), patch("src.test.run_batch", side_effect=observe):
            root = Path(tmp)
            net = read_yaml(configs / "model.yaml")
            net["model"].update(d_model=8, nhead=2, num_layers=1, dim_feedforward=16, hidden_dim=8)
            model_path = root / "model.yaml"
            model_path.write_text(yaml.safe_dump(net))
            for year in (2004, 2008, 2012):
                folder = root / str(year)
                folder.mkdir()
                days = [f"{year}-11-01", f"{year}-11-02", f"{year}-11-03"]
                (folder / "daily.csv").write_text("date,unemployment_pct,cpi_yoy_pct,gasoline_cpi_yoy_pct,treasury_10y_pct\n"
                                                   + "".join(f"{day},1,2,3,4\n" for day in days))
                (folder / "polls.csv").write_text("poll_date,dem_pct,rep_pct\n")
                (folder / "outcome.csv").write_text(f"election_day,dem_pct,rep_pct\n{days[-1]},49,47\n")
                (folder / "news.jsonl").write_text("".join(
                    json.dumps(dict(date=day, abstract=f"{day} {name}")) + "\n"
                    for day in days for name in ("drop", "keep A", "keep B", "keep C", "keep D")))
            config = read_yaml(configs / "train.yaml")
            checkpoint = root / "best.pt"
            config.update(model_config=model_path, data_root=root, train_scenarios=[2004], validation_scenarios=[2008],
                          device="cpu", epochs=2, news_aggregation="daily_document", max_articles_per_day=2,
                          news_filter=rule, previous_outcomes_pct={2000: [50, 46]}, checkpoint=checkpoint)
            train(config)
            saved = torch.load(checkpoint, weights_only=True)
            self.assertTrue(saved["dday_filter"])
            self.assertEqual(saved["model_config"]["news_filter"], rule)
            self.assertEqual(saved["filter"]["news_weight"], .01)
            self.assertEqual(saved["model_config"]["model"]["news_embedding_dim"], net["observation"]["embedding_dim"])
            test = read_yaml(configs / "test.yaml")
            test.update(data_root=root, test_scenarios=[2012], device="cpu", checkpoint=checkpoint,
                        video_days_per_second=0, predictions_csv=root / "test.csv")
            evaluate(test)
            evaluate(test)
            for year in (2008, 2012):
                first, second = sampled[year]
                self.assertEqual(len(first), 2)
                self.assertEqual(first, second)
