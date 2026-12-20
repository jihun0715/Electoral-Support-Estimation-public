"""Train the electoral filter on complete, chronological election scenarios."""

from dataclasses import asdict
from pathlib import Path
from statistics import mean
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from tqdm import tqdm

from src.data.elections import ElectionDataset, election_loader, scenario_years
from src.filtering import FilterSettings, run_batch
from src.model import ElectoralSupportModel
from src.runtime import atomic_output, cli_config, device_for, read_yaml


def _run_batches(model, batches, settings, label, *, optimizer=None):
    scores = []
    for index, elections in enumerate(batches, start=1):
        years = ", ".join(str(election.year) for election in elections)
        total_days = sum(len(election.dates) for election in elections)
        with tqdm(total=total_days, desc=f"{label} batch {index}/{len(batches)} [{years}]",
                  unit="day", dynamic_ncols=True, disable=None) as progress:
            scores.extend(run_batch(model, elections, settings, optimizer=optimizer,
                                    report_day=lambda *_: progress.update()))
    return scores


def train(config: dict) -> None:
    seed = config["seed"]
    torch.manual_seed(seed)
    settings = FilterSettings(**config["filter"])
    train_years = scenario_years(config["train_scenarios"])
    val_years = scenario_years(config["validation_scenarios"])
    if set(train_years) & set(val_years):
        raise ValueError("Training and validation scenarios must be disjoint.")
    if type(config["epochs"]) is not int or config["epochs"] < 1:
        raise ValueError("epochs must be a positive integer.")
    model_config = read_yaml(config["model_config"])
    model_config["news_filter"] = config.get("news_filter", {})
    model_config["observation"]["news_aggregation"] = config.get("news_aggregation", "article_mean")
    limit = config.get("max_articles_per_day", 8)
    if type(limit) is not int or limit < 1:
        raise ValueError("max_articles_per_day must be a positive integer.")
    model_config["observation"]["max_articles_per_day"] = limit
    model_config["model"]["news_embedding_dim"] = (
        model_config["observation"]["embedding_dim"] if settings.news_weight else None)
    if model_config["model"]["state_dim"] != 2:
        raise ValueError("Electoral training requires the two-dimensional D/R/O log-ratio state.")
    model = ElectoralSupportModel(model_config).to(device_for(config["device"]))
    model_config["news_filter"] = asdict(model.news_filter)
    columns = model.observation_config.economic_columns
    dday_filter = config.get("dday_filter", {}).get("enabled", False)
    previous = config["previous_outcomes_pct"]
    news_options = dict(all_articles=True, dday_filter=dday_filter,
                        max_articles_per_day=None if model.news_filter.enabled else model.article_limit)
    training = ElectionDataset(config["data_root"], train_years, columns, previous, seed, **news_options)
    validation = ElectionDataset(config["data_root"], val_years, columns, previous, seed, **news_options)
    train_batches = election_loader(training, config["batch_size"], shuffle=True)
    val_batches = election_loader(validation, config["batch_size"], shuffle=False)
    optimizer = torch.optim.AdamW(model.dts.parameters(), lr=config["learning_rate"])

    best = float("inf")
    for epoch in range(config["epochs"]):
        training.epoch = epoch
        label = f"Epoch {epoch + 1}/{config['epochs']}"
        model.train()
        scores = _run_batches(model, train_batches, settings, f"{label} train", optimizer=optimizer)
        model.eval()
        with torch.no_grad():
            val = _run_batches(model, val_batches, settings, f"{label} validation")
        val_objective = mean(s.objective(settings) for s in val)
        print(f"epoch {epoch+1}: training loss={mean(s.objective(settings) for s in scores):.5f}, "
              f"training prior NLL={mean(s.mean_prior_nll for s in scores):.5f}, "
              f"training news loss={mean(s.news_loss for s in scores):.5f}, "
              f"validation loss={val_objective:.5f}, validation poll NLL={mean(s.mean_poll for s in val):.5f}, "
              f"validation outcome NLL={mean(s.outcome for s in val):.5f}, "
              f"validation two_party_vote_mae_pp={mean(s.two_party_vote_error_pp for s in val):.2f}", flush=True)
        if val_objective < best:
            best = val_objective
            with atomic_output(config["checkpoint"], binary=True) as stream:
                torch.save({"model_config": model_config, "dts": model.dts.state_dict(),
                            "dday_filter": dday_filter, "filter": asdict(settings), "previous_outcomes_pct": previous,
                            "epoch": epoch + 1, "validation_loss": best, "train_scenarios": train_years,
                            "validation_scenarios": val_years}, stream)


if __name__ == "__main__":
    train(cli_config("train.yaml", __doc__))
