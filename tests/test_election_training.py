import csv
from dataclasses import replace
from hashlib import sha256
import json
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.distributions import MultivariateNormal

from src.DTs import GMM
from src.data.elections import Election, ElectionDataset, sample_news, scenario_years
from src.filtering import FilterSettings, initial_prior, run_batch, time_windows
from src.loss import outcome_nll, poll_nll, poll_observation
from src.model import correct_with_poll, shares_to_state


def settings(mode, length=4, poll_weight=1.):
    return FilterSettings(3., 0.5, [0.15, 0.5], poll_weight, 1.05, mode, length, prior_weight=0., news_weight=0.)


def election(year, days, polls):
    return Election(year, [str(i) for i in range(days)], torch.arange(days).float()[:, None],
                    [None] * days, polls, (0.46, 0.49), (0.55, 0.39))


class DayModel(nn.Module):
    """Independent day parameters make the exact gradient reach observable."""

    def __init__(self):
        super().__init__()
        self.dts = nn.Embedding(16, 2)
        nn.init.zeros_(self.dts.weight)
        self.dts.num_components = 2
        self.observation_config = SimpleNamespace(economic_columns=("day",))
        self.poll_calls = 0

    def forward(self, state, articles, economy, *, generator=None, detach_reconstruction_input=False,
                reconstruct_news=False):
        shift = self.dts(economy["day"].long())[:, None]
        return state, GMM(state.weights, state.loc + shift, state.scale_tril)

    def correct_with_poll(self, state, poll, noise):
        self.poll_calls += 1
        return correct_with_poll(state, poll, noise)


class ElectionTrainingTests(unittest.TestCase):
    def test_video_has_every_test_day_and_only_assimilated_poll_values(self):
        from imageio_ffmpeg import count_frames_and_secs
        from src.support_video import write_support_video, write_trend_video
        from src.test import evaluate

        model = DayModel()
        model.observation_config.news_aggregation = "random_article"
        model.article_limit = 1
        model.news_filter = SimpleNamespace(enabled=False)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            years = [2004, 2008]
            for year in years:
                folder = root / str(year)
                folder.mkdir()
                start = f"{year}-11-"
                (folder / "daily.csv").write_text("date,day\n" + "".join(
                    f"{start}{day + 1:02d},{day}\n" for day in range(3)))
                active_day = "01" if year == 2004 else "02"
                (folder / "polls.csv").write_text(
                    f"poll_date,dem_pct,rep_pct\n{start}{active_day},48,46\n"
                    f"{start}{active_day},50,50\n{start}03,44,49\n")
                (folder / "outcome.csv").write_text(f"election_day,dem_pct,rep_pct\n{start}03,48,47\n")
            checkpoint = root / "best.pt"
            torch.save({"model_config": {}, "dts": model.dts.state_dict(),
                        "filter": vars(settings("hybrid")), "previous_outcomes_pct": {2000: [48, 47]}},
                       checkpoint)
            config = dict(checkpoint=checkpoint, predictions_csv=root / "test.csv", data_root=root,
                          test_scenarios=years, device="cpu", seed=0, batch_size=2, poll_blackout_days=1)
            with patch("src.test.ElectoralSupportModel", return_value=model), \
                 patch("src.support_video.write_support_video", wraps=write_support_video) as render, \
                 patch("src.support_video.write_trend_video", wraps=write_trend_video) as trend:
                evaluate(config)
                with (root / "test.csv").open() as stream:
                    csv_rows = {(int(r["election_year"]), r["date"]): r for r in csv.DictReader(stream)}
                self.assertEqual(render.call_count, len(years))
                self.assertEqual(trend.call_count, len(years))
                for call, trend_call, year in zip(render.call_args_list, trend.call_args_list, years, strict=True):
                    file, video_year, days, rate = call.args
                    self.assertEqual((file, video_year, rate), (root / f"test_{year}.mp4", year, 8))
                    trend_file, trend_year, trend_days, trend_rate = trend_call.args
                    self.assertEqual((trend_file, trend_year, trend_rate), (root / f"test_{year}_trend.mp4", year, 8))
                    self.assertIs(trend_days, days)
                    self.assertEqual(count_frames_and_secs(str(file))[0], 9)
                    self.assertEqual(count_frames_and_secs(str(trend_file))[0], len(days))
                    self.assertEqual([d.date for d in days], [f"{year}-11-{i:02d}" for i in (1, 2, 3)])
                    for day in days:
                        row = csv_rows[year, day.date]
                        parties = ("dem", "rep", "other")
                        self.assertEqual(day.mean_pct, [float(row[f"{p}_pct"]) for p in parties])
                        self.assertEqual(day.sd_pp, [float(row[f"{p}_sd_pp"]) for p in parties])
                        self.assertEqual(len(day.polls_dr), int(row["poll_count"]))
                    self.assertEqual(list(days[years.index(year)].polls_dr), [(.48, .46), (.50, .50)])
                    self.assertFalse(days[-1].polls_dr)
                evaluate({**config, "predictions_csv": root / "csv_only.csv", "video_days_per_second": 0})
                self.assertEqual(render.call_count, len(years))
                self.assertEqual(trend.call_count, len(years))
                self.assertFalse(list(root.glob("csv_only*.mp4")))
                self.assertEqual((root / "test.csv").read_bytes(), (root / "csv_only.csv").read_bytes())

    def test_trend_frames_reveal_polls_in_order_and_show_only_current_sd(self):
        from src.support_video import SupportDay, write_trend_video

        days = [SupportDay(f"2016-11-0{i}", [47., 45., 8.], [1., 1., 2.], ()) for i in (1, 2, 3)]

        def frame_hashes(series):
            # Compare pixels before compression so encoder lookahead cannot affect the comparison.
            images = []
            with patch("src.support_video._video_stream") as stream:
                stream.return_value.__enter__.return_value.write.side_effect = (
                    lambda pixels: images.append(sha256(pixels).digest())
                )
                write_trend_video(Path("trend.mp4"), 2016, series, 8)
            return images

        baseline = frame_hashes(days)
        changed = frame_hashes([days[0], replace(days[1], sd_pp=[4., 3., 2.]), days[2]])
        self.assertEqual(changed[0], baseline[0])
        self.assertNotEqual(changed[1], baseline[1])
        self.assertEqual(changed[2], baseline[2])

        with_poll = frame_hashes([days[0], replace(days[1], polls_dr=[(.72, .22)]), days[2]])
        self.assertEqual(with_poll[0], baseline[0])
        self.assertNotEqual(with_poll[1], baseline[1])
        self.assertNotEqual(with_poll[2], baseline[2])

    def test_news_resampling_and_zero_text(self):
        days = {"A": 0, "B": 1, "C": 2}
        records = [("A", "title only", None), ("B", "also title only", "   "),
                   ("A", "first", "summary"), ("A", "second", "another")]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "news.jsonl"
            path.write_text("".join(json.dumps(dict(date=d, title=t, abstract=a)) + "\n"
                                    for d, t, a in records))
            draws = [sample_news(path, days, random.Random(seed)) for seed in range(150)]
            self.assertTrue(all(items[1:] == [None, None] for items in draws))
            first = sum(items[0] == "first\nsummary" for items in draws)
            self.assertTrue(50 < first < 100)
            self.assertEqual({items[0] for items in draws}, {"first\nsummary", "second\nanother"})
        self.assertEqual(scenario_years("2012, 2016"), [2012, 2016])

    def test_dataset_collects_valid_articles_by_date_in_file_order(self):
        dates = ["2016-11-06", "2016-11-07", "2016-11-08"]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "2016"
            folder.mkdir()
            (folder / "daily.csv").write_text("date,value\n" + "".join(f"{day},1\n" for day in dates))
            (folder / "polls.csv").write_text("poll_date,dem_pct,rep_pct\n")
            (folder / "outcome.csv").write_text(f"election_day,dem_pct,rep_pct\n{dates[-1]},48,46\n")
            dataset = ElectionDataset(Path(tmp), [2016], ["value"], {2012: [51, 47]}, 42, all_articles=True)
            self.assertEqual(dataset[0].news, [[], [], []])
            records = [(0, "A", "first"), (2, "", "third"), (1, "unusable", "  "), (0, "B", "second")]
            (folder / "news.jsonl").write_text("".join(
                json.dumps(dict(date=dates[d], title=t, abstract=a)) + "\n" for d, t, a in records))
            for epoch in (0, 1):
                dataset.epoch = epoch
                scenario = dataset[0]
                self.assertEqual([scenario.articles_on(i) for i in range(3)],
                                 [["A\nfirst", "B\nsecond"], [], ["third"]])

            archive = folder / "news.jsonl"
            with archive.open("a") as stream:
                for i in range(20):
                    stream.write(json.dumps(dict(date=dates[0], title="", abstract=str(i))) + "\n")
            all_valid = dataset[0].articles_on(0)
            capped = ElectionDataset(Path(tmp), [2016], ["value"], {2012: [51, 47]}, 42,
                                     all_articles=True, max_articles_per_day=8)
            samples = set()
            for epoch in range(4):
                capped.epoch = epoch
                news = capped[0].news
                self.assertEqual(news, capped[0].news)
                self.assertEqual(news[1:], [[], ["third"]])
                indices = [all_valid.index(text) for text in news[0]]
                self.assertEqual(len(indices), 8)
                self.assertEqual(indices, sorted(set(indices)))
                samples.add(tuple(indices))
            self.assertGreater(len(samples), 1)

    def test_observation_and_point_losses(self):
        p = torch.tensor([[0.48, 0.46], [0.51, 0.49]], dtype=torch.float64)
        y, r = poll_observation(p, moe95_pp=3, boundary_other_pct=0.5)
        adjusted = p.clone()
        adjusted[1] *= 0.995
        torch.testing.assert_close(y, shares_to_state(adjusted))
        n = (1.959963984540054 / 0.06) ** 2
        for i, row in enumerate(adjusted):
            jac = torch.autograd.functional.jacobian(shares_to_state, row)
            cov = (row.diag() - torch.outer(row, row)) / n
            torch.testing.assert_close(r[i], jac @ cov @ jac.T)
        state = initial_prior(y[0], 4, [0.15, 0.5], y)
        torch.testing.assert_close(state.loc.mean(1)[0], y[0])
        self.assertEqual(len(state.loc[0].unique(dim=0)), 4)
        for scale in state.scale_tril[0]:
            torch.testing.assert_close(scale, state.scale_tril[0, 0])
        scale = state.scale_tril[0]
        cov = scale @ scale.mT
        expected_poll = (state.weights[0] * MultivariateNormal(state.loc[0], cov + r[1]).log_prob(y[1]).exp()).sum()
        expected_outcome = state.distribution().log_prob(y[1:2])
        torch.testing.assert_close(poll_nll(state, y[1:2], r[1])[0], -expected_poll.log())
        torch.testing.assert_close(outcome_nll(state, y[1:2]), -expected_outcome)

    def test_prior_loss_covers_poll_free_windows_and_is_training_only(self):
        from src.model import ElectoralSupportModel
        from src.runtime import read_yaml

        config = read_yaml(Path(__file__).resolve().parents[1] / "configs/model.yaml")
        config["model"].update(d_model=8, nhead=2, num_layers=1, dim_feedforward=16)
        with patch("src.model.pipeline.FrozenQwenEncoder", return_value=nn.Identity()):
            model = ElectoralSupportModel(config)
        e = election(2004, 5, {})
        e.economy = e.economy.expand(-1, len(model.observation_config.economic_columns))
        cfg = replace(settings("fixed_steps", 2), outcome_weight=0., prior_weight=2.)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.)
        daily_nll = []

        def fixed_target(prior):
            return prior.loc[:, 0].detach()

        def record_loss(module, inputs, outputs):
            reconstructed, _ = outputs
            daily_nll.append(-reconstructed.log_prob(fixed_target(inputs[0])).item())

        hook = model.register_forward_hook(record_loss)
        with patch.object(GMM, "sample", fixed_target):
            score, = run_batch(model, [e], cfg, optimizer=optimizer)
        hook.remove()
        self.assertEqual(len(daily_nll), len(e.dates))
        self.assertAlmostEqual(score.objective(cfg), 2 * sum(daily_nll) / len(daily_nll), places=6)
        self.assertGreater(model.dts.component_embedding.decoder[-1].weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.dts.conditional_transformer.parameters()))
        with patch.object(GMM, "sample", side_effect=AssertionError("unexpected prior sample")):
            run_batch(model, [e], cfg)
            run_batch(model, [e], replace(cfg, prior_weight=0.), optimizer=optimizer)

    def test_three_boundary_modes(self):
        e = election(2004, 12, {i: [(0.5, 0.45)] for i in [1, 8, 10]})
        self.assertEqual(list(time_windows(e, settings("fixed_steps"))), [(0, 4), (4, 8), (8, 12)])
        self.assertEqual(list(time_windows(e, settings("after_poll"))), [(0, 2), (2, 9), (9, 11), (11, 12)])
        self.assertEqual(list(time_windows(e, settings("hybrid"))),
                         [(0, 2), (2, 6), (6, 9), (9, 11), (11, 12)])

    def test_zero_weight_remains_zero_after_an_extreme_poll(self):
        weights = torch.tensor([[0., 1.]], requires_grad=True)
        state = GMM(weights, torch.tensor([[[0., 0.], [20., 20.]]]),
                    torch.eye(2).expand(1, 2, 2, 2))
        y = torch.zeros(1, 2)
        noise = torch.eye(2)
        loss = poll_nll(state, y, noise)
        expected = -MultivariateNormal(state.loc[0, 1], 2 * noise).log_prob(y)
        torch.testing.assert_close(loss, expected)
        corrected = correct_with_poll(state, y, noise)
        torch.testing.assert_close(corrected.weights, weights)
        (loss.sum() + corrected.weights.sum()).backward()
        self.assertTrue(torch.isfinite(weights.grad).all())

    def test_gradient_and_async_batch_boundaries(self):
        a = election(2004, 4, {1: [(0.48, 0.45), (0.49, 0.44)]})
        b = election(2008, 6, {3: [(0.5, 0.45)]})
        for mode in ("fixed_steps", "after_poll", "hybrid"):
            model = DayModel()
            cfg = settings(mode, poll_weight=0)
            scores = run_batch(model, [a, b], cfg)
            self.assertEqual(model.poll_calls, 3)
            for batched, e in zip(scores, [a, b]):
                separate, = run_batch(model, [e], cfg)
                self.assertAlmostEqual(batched.poll_sum, separate.poll_sum, places=5)
                self.assertAlmostEqual(batched.outcome, separate.outcome, places=5)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.)
            run_batch(model, [a], cfg, optimizer=optimizer)
            grad = model.dts.weight.grad
            self.assertEqual(bool(grad[0].abs().sum() > 0), mode == "fixed_steps")
            self.assertGreater(grad[3].abs().sum().item(), 0.)

    def test_training_correction_is_sampled_per_poll_day(self):
        cfg = settings("fixed_steps")
        model = DayModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.)
        polls = [(0.48, 0.44), (0.49, 0.45)]
        e = election(2004, 4, {0: polls, 2: polls})
        calls = []
        with patch("src.filtering.torch.rand", side_effect=[torch.tensor(.3), torch.tensor(.1)]) as draw:
            score, = run_batch(model, [e], cfg, optimizer=optimizer,
                               report_day=lambda *_: calls.append(model.poll_calls))
        self.assertEqual(draw.call_count, 2)
        self.assertEqual(calls, [0, 0, 2, 2])
        self.assertEqual(score.poll_count, 4)
        baseline, = run_batch(model, [e], replace(cfg, poll_correction_prob=0.), optimizer=optimizer)
        self.assertEqual(score.poll_sum, baseline.poll_sum)
        self.assertNotEqual(score.outcome, baseline.outcome)

    def test_training_polls_change_supervision_only_when_correction_disabled(self):
        model = DayModel()
        cfg = replace(settings("hybrid"), poll_correction_prob=0.)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.)

        def train_with(polls):
            daily = []
            gradients = []
            hook = optimizer.register_step_pre_hook(
                lambda *_: gradients.append(model.dts.weight.grad.clone()))
            scenario = election(2004, 4, {1: polls})
            score, = run_batch(model, [scenario], cfg, optimizer=optimizer,
                               report_day=lambda year, day, n, state: daily.append(state.loc.detach().clone()))
            hook.remove()
            self.assertEqual(len(gradients), 2)
            self.assertEqual(gradients[1][1].abs().sum().item(), 0.)
            return score, daily, gradients[0]

        first, before, grad1 = train_with([(0.48, 0.44), (0.49, 0.45)])
        second, after, grad2 = train_with([(0.39, 0.52), (0.40, 0.54)])
        self.assertEqual(model.poll_calls, 0)
        self.assertEqual((first.poll_count, second.poll_count), (2, 2))
        self.assertNotAlmostEqual(first.poll_sum, second.poll_sum)
        self.assertFalse(torch.allclose(grad1[1], grad2[1]))
        self.assertEqual(first.outcome, second.outcome)
        torch.testing.assert_close(torch.stack(before), torch.stack(after))

    def test_steps_once_per_supervised_window_group(self):
        model = DayModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        polls = {1: [(0.48, 0.45)]}
        batch = [election(2004, 5, polls), election(2008, 7, polls)]
        steps = []
        days = []
        optimizer.register_step_post_hook(lambda *_: steps.append(days[-1]))

        def report_day(year, day, *_):
            days.append((year, day))
            if (year, day) == (2004, "2"):
                self.assertGreater(model.dts.weight[1].abs().sum().item(), 0.)

        run_batch(model, batch, settings("fixed_steps", 2), optimizer=optimizer, report_day=report_day)
        self.assertEqual(steps, [(2008, "1"), (2008, "5"), (2008, "6")])

    def test_same_day_conditional_losses_and_outcome_is_score_only(self):
        e = election(2004, 4, {0: [(0.48, 0.44), (0.49, 0.45)]})
        model = DayModel()
        def trace():
            rows = []
            score, = run_batch(model, [e], settings("hybrid"),
                               report_day=lambda y, day, n, state: rows.append(state.loc.clone()))
            return score, rows
        first, rows1 = trace()
        e.polls[0].reverse()
        e.outcome_shares = (0.40, 0.50)
        second, rows2 = trace()
        self.assertEqual(first.poll_count, 2)
        self.assertTrue(math.isclose(first.poll_sum, second.poll_sum, abs_tol=2e-5))
        self.assertNotAlmostEqual(first.outcome, second.outcome)
        for a, b in zip(rows1, rows2):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
