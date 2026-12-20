"""Measure how paired headlines and economic inputs move two-party vote estimates."""

from pathlib import Path

import torch

from src.data.elections import ElectionDataset
from src.filtering import FilterSettings
from src.model import ElectoralSupportModel
from src.runtime import cli_config, device_for
from .experiment import read_news, run, training_bounds
from .report import report


def evaluate(config):
    checkpoint = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
    spec = checkpoint["model_config"]
    override = config.get("prompt_based_filter")
    if override is not None:
        rule = spec.get("news_filter", {})
        if override and (not rule.get("prompt") or "threshold" not in rule):
            raise ValueError("This checkpoint has no saved news filter prompt or threshold.")
        spec["news_filter"] = {**rule, "enabled": override}
    synthetic = read_news(config["synthetic_news"])
    if not checkpoint.get("train_scenarios"):
        raise ValueError("The checkpoint must list train_scenarios for the 10th and 90th percentiles.")
    bounds = training_bounds(config["data_root"], checkpoint["train_scenarios"])
    model = ElectoralSupportModel(spec)
    model.dts.load_state_dict(checkpoint["dts"])
    model.to(device_for(config["device"])).eval()
    settings = FilterSettings(**checkpoint["filter"])
    mask = checkpoint.get("dday_filter", False)
    dataset = ElectionDataset(config["data_root"], config["test_scenarios"],
                              model.observation_config.economic_columns, checkpoint["previous_outcomes_pct"],
                              config["seed"], dday_filter=mask, all_articles=True,
                              max_articles_per_day=None if model.news_filter.enabled else model.article_limit)
    for election in dataset:
        series, counts = run(model, election, settings, synthetic, bounds, mask)
        report(Path(config["output_dir"]) / str(election.year), election, series, counts,
               {**config, "prompt_based_filter": model.news_filter.enabled, "dday_filter": mask,
                "train_scenarios": checkpoint["train_scenarios"],
                "observation": spec["observation"], "news_filter": spec.get("news_filter", {})})


if __name__ == "__main__":
    evaluate(cli_config("ablation.yaml", __doc__))
