import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from src.ablation.experiment import DAYS, economic_paths, news_inputs, read_news, run
from src.ablation.report import comparisons
from src.data.elections import Election
from src.filtering import FilterSettings, run_batch
from src.model.state import mean_two_party_share
from tests.test_news_filter import StubNewsEncoder, model_for


class AblationTests(unittest.TestCase):
    def test_paired_articles_and_isolated_indicators(self):
        rows = read_news(Path(__file__).resolve().parents[1] / "dataset/synthetic/news.jsonl")
        for row in rows:
            for kind in ("bad", "neutral"):
                self.assertEqual(row["D_" + kind].replace("Democratic", "Republican"), row["R_" + kind])
        x = torch.arange(505.).view(101, 5)
        paths = economic_paths(x, torch.tensor([[1.] * 4, [2.] * 4]))
        self.assertEqual(len(paths), 20)
        for i, path in enumerate(paths.values()):
            mask = torch.arange(5) != i // 5
            torch.testing.assert_close(path[:, mask], x[1:, mask])
        torch.testing.assert_close(paths["cpi_yoy_pct_plus"][:, 1], x[1:, 1] + 1)
        torch.testing.assert_close(paths["treasury_10y_pct_hold"][:, 3], x[0, 3].expand(DAYS))

    @patch("src.model.pipeline.FrozenQwenEncoder", StubNewsEncoder)
    def test_filter_and_matched_replacement(self):
        model = model_for("article_mean")
        row = dict(D_bad="drop", R_bad="keep C", D_neutral="edge", R_neutral="edge")
        counts = Counter()
        news = news_inputs(model, ["keep A", "keep B"], row, None, counts)
        self.assertEqual(counts["bad_asymmetric"], 1)
        self.assertEqual((counts["D_bad_replaced"], counts["R_bad_replaced"]), (0, 1))
        self.assertEqual(model.text_encoder.calls.count("keep B"), 1)
        torch.testing.assert_close(news["D_bad_added"], news["real"])
        torch.testing.assert_close(news["D_bad"], torch.zeros(32))
        torch.testing.assert_close(news["R_bad_added"], model._news_for_day(["keep C", "keep B"], None))

    @patch("src.model.pipeline.FrozenQwenEncoder", StubNewsEncoder)
    def test_real_path_matches_blackout_and_masks_election_day(self):
        torch.manual_seed(2)
        settings = FilterSettings(3., .5, [.15, .5], 1., 1., "fixed_steps", 30)
        e = Election(2016, list(range(103)), torch.rand(103, 4), [["keep A", "keep B", "keep C"]] * 102 + [[]],
                     {2: [(.51, .45)], 3: [(.10, .88)], 102: [(.88, .10)]}, (.48, .45), (.46, .47))
        rows = [dict(D_bad="keep C", R_bad="keep B", D_neutral="edge", R_neutral="edge")] * DAYS
        for mode, enabled in (("article_mean", True), ("daily_document", False)):
            model = model_for(mode, enabled=enabled).eval()
            baseline = []
            run_batch(model, [replace(e, polls={2: e.polls[2]})], settings,
                      report_day=lambda *args: baseline.append(100 * mean_two_party_share(args[-1]).item()))
            series, counts = run(model, e, settings, rows, torch.zeros(2, 4), True)
            self.assertEqual(len(series), 28)
            self.assertEqual(counts["D_bad"], 99)
            torch.testing.assert_close(series["real"], baseline[-DAYS:], atol=1e-4, rtol=0)
            self.assertAlmostEqual(comparisons(series)["R_bad - D_bad"]["final"],
                                   series["R_bad"][-1] - series["D_bad"][-1])
