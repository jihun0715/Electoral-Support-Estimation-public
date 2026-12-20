"""Evaluate a trained DT with daily news updates and analytic corrections for published polls."""

import csv
from pathlib import Path
from statistics import mean
import sys

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from tqdm import tqdm

from src.data.elections import ElectionDataset, election_loader
from src.filtering import FilterSettings, run_batch
from src.model import ElectoralSupportModel, support_moments
from src.runtime import atomic_output, cli_config, device_for


@torch.no_grad()
def evaluate(config: dict):
    blackout_days = config.get("poll_blackout_days", 0)
    if type(blackout_days) is not int or blackout_days < 0:
        raise ValueError("poll_blackout_days must be a nonnegative integer.")
    video_rate = config.get("video_days_per_second", 8)
    if type(video_rate) is not int or video_rate < 0:
        raise ValueError("video_days_per_second must be a nonnegative integer.")
    csv_path = Path(config["predictions_csv"])
    if Path(config["checkpoint"]).resolve() == csv_path.resolve():
        raise ValueError("checkpoint and predictions_csv must be different files.")
    checkpoint = torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
    model = ElectoralSupportModel(checkpoint["model_config"])
    model.dts.load_state_dict(checkpoint["dts"])
    model.to(device_for(config["device"])).eval()
    settings = FilterSettings(**checkpoint["filter"])
    dataset = ElectionDataset(config["data_root"], config["test_scenarios"],
                              model.observation_config.economic_columns,
                              checkpoint["previous_outcomes_pct"], config["seed"],
                              dday_filter=checkpoint.get("dday_filter", False),
                              all_articles=True, max_articles_per_day=None if model.news_filter.enabled else model.article_limit)
    batches = election_loader(dataset, config["batch_size"], shuffle=False)
    scores = []
    video_days = {year: [] for year in dataset.years} if video_rate else {}
    if video_rate:
        from src.support_video import SupportDay, write_support_video, write_trend_video

        video_outputs = {
            year: ((csv_path.with_name(f"{csv_path.stem}_{year}.mp4"), write_support_video),
                   (csv_path.with_name(f"{csv_path.stem}_{year}_trend.mp4"), write_trend_video))
            for year in dataset.years
        }
        checkpoint_path = Path(config["checkpoint"]).resolve()
        if any(path.resolve() == checkpoint_path for outputs in video_outputs.values() for path, _ in outputs):
            raise ValueError("The video output would overwrite the checkpoint.")
    with atomic_output(csv_path) as stream:
        writer = csv.writer(stream)
        writer.writerow(["election_year", "date", "poll_count", "dem_pct", "rep_pct", "other_pct",
                         "dem_sd_pp", "rep_sd_pp", "other_sd_pp"])

        def report_day(year, day, n_polls, state):
            shares, cov = support_moments(state)
            mean_pct = (100 * shares[0]).tolist()
            sd_pp = (100 * cov[0].diagonal().clamp_min(0).sqrt()).tolist()
            writer.writerow([year, day, n_polls, *mean_pct, *sd_pp])
            if video_rate:
                video_days[year].append(SupportDay(day, mean_pct, sd_pp, polls_by_date.get((year, day), ())))
            progress.update()

        for index, batch in enumerate(batches, start=1):
            if blackout_days:
                for election in batch:
                    # Daily panels are consecutive and end on election day.
                    cutoff = len(election.dates) - blackout_days
                    election.polls = {day: polls for day, polls in election.polls.items() if day < cutoff}
            if video_rate:
                polls_by_date = {(e.year, e.dates[d]): polls for e in batch for d, polls in e.polls.items()}
            years = ", ".join(str(e.year) for e in batch)
            total_days = sum(len(e.dates) for e in batch)
            with tqdm(total=total_days, desc=f"Test batch {index}/{len(batches)} [{years}]",
                      unit="day", dynamic_ncols=True, disable=None) as progress:
                scores.extend(run_batch(model, batch, settings, report_day=report_day))
    for year, days in video_days.items():
        for path, render in video_outputs[year]:
            print(f"Rendering {len(days)} days to {path}", flush=True)
            render(path, year, days, video_rate)
    for score in scores:
        print(f"{score.year}: polls={score.poll_count}, poll_nll={score.mean_poll:.5f}, "
              f"outcome_nll={score.outcome:.5f}, objective={score.objective(settings):.5f}, "
              f"two_party_vote_error_pp={score.two_party_vote_error_pp:.2f}")
    if len(scores) > 1:
        print(f"test two_party_vote_mae_pp={mean(s.two_party_vote_error_pp for s in scores):.2f}")
    return scores


if __name__ == "__main__":
    evaluate(cli_config("test.yaml", __doc__))
