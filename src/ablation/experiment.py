"""Run all interventions from one common pre-blackout GMM."""
import csv
import json
from collections import Counter
from pathlib import Path

import torch
from tqdm import tqdm

from src.filtering import _batched, initial_prior
from src.loss import poll_observation
from src.model import shares_to_state
from src.model.observation import BASE_ECONOMIC_COLUMNS as INDICATORS
from src.model.state import mean_two_party_share

DAYS = 100
STREAMS = ("D_bad", "R_bad", "D_neutral", "R_neutral")


def read_news(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    if len(rows) != DAYS or any(row["day"] != i or not all(row[k].strip() for k in STREAMS)
                                for i, row in enumerate(rows, 1)):
        raise ValueError("Expected 100 ordered days with paired fictional and neutral articles.")
    return rows


def training_bounds(root, years):
    rows = []
    for year in years:
        with (Path(root) / str(year) / "daily.csv").open(encoding="utf-8") as f:
            rows.extend([float(row[k]) for k in INDICATORS] for row in csv.DictReader(f))
    return torch.quantile(torch.tensor(rows), torch.tensor([.1, .9]), dim=0)


def economic_paths(economy, bounds):
    actual = economy[-DAYS:]
    paths = {}
    for i, name in enumerate(INDICATORS):
        changes = dict(hold=economy[-DAYS - 1, i], plus=actual[:, i] + 1, minus=actual[:, i] - 1,
                       low=bounds[0, i], high=bounds[1, i])
        for mode, values in changes.items():
            path = actual.clone()
            path[:, i] = values
            paths[f"{name}_{mode}"] = path
    return paths


def news_inputs(model, articles, row, rng, counts):
    selected = model.select_news(articles, rng)
    real = model.aggregate_news(selected)
    news = dict(real=real, no_news=torch.zeros_like(real))
    full = len(selected) == model.article_limit
    rest = selected[1:] if full else selected
    passed = {}
    for key in STREAMS:
        sample = model.select_news([row[key]]) if row else []
        passed[key] = int(bool(sample))
        news[key] = model.aggregate_news(sample)
        if key.endswith("_bad"):
            # In a full selection both parties replace the same first article.
            counts[key + "_replaced"] += int(full and bool(sample))
            mixed = model.aggregate_news(sample + rest) if sample and rest else news[key]
            news[key + "_added"] = mixed if sample else real
    counts.update(passed)
    for kind in ("bad", "neutral"):
        counts[kind + "_asymmetric"] += passed["D_" + kind] != passed["R_" + kind]
    return news


@torch.no_grad()
def run(model, election, settings, synthetic, bounds, dday_filter):
    cutoff = len(election.dates) - DAYS
    if cutoff < 1:
        raise ValueError("Need at least one prior day before the 100-day blackout.")
    ref = next(model.dts.parameters())
    prior = initial_prior(shares_to_state(ref.new_tensor(election.previous_shares)),
                          model.dts.num_components, settings.prior_std_z, ref)
    rng = torch.Generator().manual_seed(election.news_seed)
    columns = model.observation_config.economic_columns
    for d in tqdm(range(cutoff), desc=f"{election.year} history", disable=None):
        economy = dict(zip(columns, election.economy[d:d + 1].unbind(1)))
        prior = model.correct_with_news(prior, [election.articles_on(d)], economy, generator=rng)
        for poll in election.polls.get(d, ()):
            y, noise = poll_observation(torch.tensor([poll], dtype=torch.float64),
                                        moe95_pp=settings.poll_moe95_pp,
                                        boundary_other_pct=settings.boundary_other_pct)
            prior = model.correct_with_poll(prior, y, noise)

    paths = economic_paths(election.economy, bounds)
    names = ["real", "no_news", *STREAMS, "D_bad_added", "R_bad_added", *paths]
    state = _batched([prior] * len(names))
    values = torch.stack([paths.get(k, election.economy[-DAYS:]) for k in names], dim=1).to(ref)
    counts, predictions = Counter(), []
    for i in tqdm(range(DAYS), desc=f"{election.year} ablation", disable=None):
        d = cutoff + i
        masked = dday_filter and i == DAYS - 1
        news = news_inputs(model, [] if masked else election.articles_on(d),
                           None if masked else synthetic[i], rng, counts)
        # One row per independent trajectory. Only the real news vector is shared.
        text = torch.stack([news.get(name, news["real"]) for name in names])
        measurement = torch.cat((text.to(ref), values[i]), dim=1).unsqueeze(1)
        _, state = model.dts(state, {"measurement": measurement})
        predictions.append(100 * mean_two_party_share(state))
    return dict(zip(names, torch.stack(predictions).T.cpu().tolist())), dict(counts)
