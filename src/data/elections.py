"""Read chronological election panels and their daily articles."""

import csv
import json
import math
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


def scenario_years(value: str | int | Sequence[int]) -> list[int]:
    if isinstance(value, str):
        value = [year.strip() for year in value.split(",")]
    elif type(value) is int:
        value = [value]
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("Select at least one election year.")
    if not all(str(year).isascii() and str(year).isdigit() and len(str(year)) == 4 for year in value):
        raise ValueError(f"Expected four-digit election years, got {value!r}.")
    years = list(map(int, value))
    if len(set(years)) != len(years):
        raise ValueError(f"Repeated election year in {years}.")
    return years


def _fractions(dem_pct, rep_pct) -> tuple[float, float]:
    dem, rep = float(dem_pct), float(rep_pct)
    if not (0 < dem < 100 and 0 < rep < 100 and dem + rep <= 100 + 1e-10):
        raise ValueError(f"Invalid Democratic/Republican percentages: {dem}, {rep}.")
    return dem / 100, rep / 100


def _outcome(path: Path) -> tuple[str, tuple[float, float]]:
    with path.open(encoding="utf-8", newline="") as stream:
        row, = csv.DictReader(stream)
    return row["election_day"], _fractions(row["dem_pct"], row["rep_pct"])


def _valid_articles(path: Path, dates: dict[str, int], skip_date: str | None) -> Iterator[tuple[int, str]]:
    if not path.is_file():
        return  # News is optional.
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            article = json.loads(line)
            if article["date"] == skip_date:
                continue
            day = dates[article["date"]]
            abstract = (article.get("abstract") or "").strip()
            if abstract:
                title = (article.get("title") or "").strip()
                yield day, f"{title}\n{abstract}" if title else abstract


def _daily_news(path: Path, dates: dict[str, int], rng: random.Random,
                limit: int | None, skip_date: str | None = None) -> list[list[str]]:
    """Uniform per-day reservoirs over valid rows, returned in original file order."""
    articles = _valid_articles(path, dates, skip_date)
    chosen = [[] for _ in dates]
    if limit is None:
        for day, text in articles:
            chosen[day].append(text)
        return chosen
    seen = [0] * len(dates)
    for day, text in articles:
        seen[day] += 1
        if seen[day] <= limit:
            chosen[day].append((seen[day], text))
        else:
            slot = rng.randrange(seen[day])
            if slot < limit:
                chosen[day][slot] = (seen[day], text)
    return [[text for _, text in sorted(group)] for group in chosen]


def sample_news(path: Path, dates: dict[str, int], rng: random.Random,
                skip_date: str | None = None) -> list[str | None]:
    """Reproduce the original one-article reservoir for older checkpoints."""
    return [group[0] if group else None for group in _daily_news(path, dates, rng, 1, skip_date)]


@dataclass
class Election:
    year: int
    dates: list[str]
    economy: Tensor
    news: list[list[str]] | list[str | None]
    polls: dict[int, list[tuple[float, float]]]
    previous_shares: tuple[float, float]
    outcome_shares: tuple[float, float]
    news_seed: int = 0

    def articles_on(self, day: int) -> list[str]:
        articles = self.news[day]
        if isinstance(articles, str):
            return [articles]
        return articles if articles is not None else []


class ElectionDataset(Dataset):
    def __init__(self, root: Path, years, economic_columns: Sequence[str],
                 previous_outcomes_pct: dict, seed: int, *, all_articles: bool = False,
                 max_articles_per_day: int | None = None, dday_filter: bool = False):
        self.root = Path(root)
        self.years = scenario_years(years)
        self.columns = tuple(economic_columns)
        self.previous_outcomes_pct = {int(year): values for year, values in previous_outcomes_pct.items()}
        self.seed = seed
        if type(dday_filter) is not bool:
            raise ValueError("dday_filter.enabled must be a boolean.")
        self.dday_filter = dday_filter
        self.all_articles = all_articles
        self.max_articles_per_day = max_articles_per_day
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.years)

    def __getitem__(self, index: int) -> Election:
        year = self.years[index]
        folder = self.root / str(year)
        with (folder / "daily.csv").open(encoding="utf-8", newline="") as stream:
            days = list(csv.DictReader(stream))
        dates = [row["date"] for row in days]
        calendar = [date.fromisoformat(day) for day in dates]
        if not dates or any(b - a != timedelta(days=1) for a, b in zip(calendar, calendar[1:])):
            raise ValueError(f"{folder}/daily.csv must contain consecutive days in chronological order.")
        positions = {day: i for i, day in enumerate(dates)}
        economy = []
        for row in days:
            values = []
            for name in self.columns:
                raw = row[name]
                if not raw or not math.isfinite(float(raw)):
                    raise ValueError(f"{year} {row['date']}: missing enabled economic indicator {name}.")
                values.append(float(raw))
            economy.append(values)

        polls = {}
        with (folder / "polls.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                polls.setdefault(positions[row["poll_date"]], []).append(_fractions(row["dem_pct"], row["rep_pct"]))
        outcome_day, outcome = _outcome(folder / "outcome.csv")
        if outcome_day != dates[-1]:
            raise ValueError(f"{year}: the election outcome must fall on the final panel date.")
        previous_path = self.root / str(year - 4) / "outcome.csv"
        if previous_path.is_file():
            previous_day, previous = _outcome(previous_path)
            if previous_day >= dates[0]:
                raise ValueError(f"{year}: prior election must precede the first panel day.")
        elif year - 4 in self.previous_outcomes_pct:
            previous = _fractions(*self.previous_outcomes_pct[year - 4])
        else:
            raise ValueError(f"Missing {previous_path}; supply {year - 4} in previous_outcomes_pct.")
        news_path = folder / "news.jsonl"
        rng = random.Random(f"{self.seed}/{self.epoch}/{year}")
        skip_date = outcome_day if self.dday_filter else None
        if self.all_articles:
            news = _daily_news(news_path, positions, rng, self.max_articles_per_day, skip_date)
        else:
            news = sample_news(news_path, positions, rng, skip_date)
        return Election(year, dates, torch.tensor(economy, dtype=torch.float32), news, polls,
                        previous, outcome, rng.getrandbits(63))


def election_loader(dataset: ElectionDataset, batch_size: int, *, shuffle: bool) -> DataLoader:
    """Keep complete trajectories in a batch. Only the order of elections is shuffled."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    generator = torch.Generator().manual_seed(dataset.seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
                      collate_fn=list)
