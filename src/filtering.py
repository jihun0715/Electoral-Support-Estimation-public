"""Batched election rollouts shared by training, validation and inference."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import zip_longest
import math

import torch

from src.DTs import GMM
from src.data.elections import Election
from src.loss import outcome_nll, poll_nll, poll_observation
from src.model import ElectoralSupportModel, shares_to_state
from src.model.state import mean_two_party_share


@dataclass(frozen=True)
class FilterSettings:
    poll_moe95_pp: float
    boundary_other_pct: float
    prior_std_z: list[float]
    poll_weight: float
    outcome_weight: float
    detach_mode: str
    unroll_length: int
    prior_weight: float = 1.0
    news_weight: float = 0.01
    poll_correction_prob: float = 0.2

    def __post_init__(self):
        if self.detach_mode not in {"fixed_steps", "after_poll", "hybrid"}:
            raise ValueError("detach_mode must be fixed_steps, after_poll or hybrid.")
        if type(self.unroll_length) is not int or self.unroll_length <= 0:
            raise ValueError("unroll_length must be a positive number of days.")
        if not 0 <= self.poll_correction_prob <= 1:
            raise ValueError("poll_correction_prob must be between 0 and 1.")
        if not 0 < self.poll_moe95_pp < 100 or not 0 < self.boundary_other_pct < 100:
            raise ValueError("poll_moe95_pp and boundary_other_pct must lie between 0 and 100.")
        if len(self.prior_std_z) != 2 or not all(math.isfinite(x) and x > 0 for x in self.prior_std_z):
            raise ValueError("prior_std_z must contain two positive finite ALR standard deviations.")
        weights = (self.poll_weight, self.outcome_weight)
        if not all(math.isfinite(w) and w >= 0 for w in weights) or sum(weights) == 0:
            raise ValueError("Loss weights must be finite, nonnegative and have positive total mass.")
        if not math.isfinite(self.prior_weight) or self.prior_weight < 0:
            raise ValueError("prior_weight must be finite and nonnegative.")
        if not math.isfinite(self.news_weight) or self.news_weight < 0:
            raise ValueError("news_weight must be finite and nonnegative.")


def time_windows(scenario: Election, settings: FilterSettings):
    """Yield [start, stop) intervals; a poll day belongs to the interval it supervises."""
    start = 0
    for stop in range(1, len(scenario.dates) + 1):
        at_poll = settings.detach_mode != "fixed_steps" and bool(scenario.polls.get(stop - 1))
        at_limit = settings.detach_mode != "after_poll" and stop - start >= settings.unroll_length
        if at_poll or at_limit or stop == len(scenario.dates):
            yield start, stop
            start = stop


def initial_prior(center, num_components: int, std_z, reference: torch.Tensor) -> GMM:
    """Equal masses and widths, distinct symmetric centers around the initial ALR state."""
    center = center.to(reference)
    std = reference.new_tensor(std_z)
    angles = torch.arange(num_components, device=reference.device, dtype=reference.dtype)
    angles = (angles + 0.5) * (2 * math.pi / num_components)
    offsets = torch.stack((angles.cos(), angles.sin()), dim=-1)
    offsets = (offsets - offsets.mean(dim=0)) * std
    loc = (center + offsets).unsqueeze(0)
    scale = torch.diag(std).expand(1, num_components, 2, 2)
    return GMM(reference.new_full((1, num_components), 1 / num_components), loc, scale)


@dataclass
class Scores:
    year: int
    poll_sum: float = 0.
    poll_count: int = 0
    outcome: float = 0.
    two_party_vote_error_pp: float = math.nan
    mean_prior_nll: float = 0.
    news_loss: float = 0.

    @property
    def mean_poll(self):
        return self.poll_sum / self.poll_count if self.poll_count else 0.

    def objective(self, settings: FilterSettings):
        return (settings.poll_weight * self.mean_poll + settings.outcome_weight * self.outcome
                + settings.prior_weight * self.mean_prior_nll + settings.news_weight * self.news_loss)


def _batched(states):
    return GMM(torch.cat([s.weights for s in states]), torch.cat([s.loc for s in states]),
               torch.cat([s.scale_tril for s in states]))


def _row(mixture: GMM, i: int) -> GMM:
    return GMM(mixture.weights[i:i+1], mixture.loc[i:i+1], mixture.scale_tril[i:i+1])


def run_batch(model: ElectoralSupportModel, scenarios: list[Election], settings: FilterSettings,
              *, optimizer=None, report_day=None) -> list[Scores]:
    """Update the weights after each window group with loss, then carry its detached GMMs forward."""
    reference = next(model.dts.parameters())
    states = [initial_prior(shares_to_state(reference.new_tensor(e.previous_shares)),
                            model.dts.num_components, settings.prior_std_z, reference) for e in scenarios]
    news_rngs = [torch.Generator().manual_seed(e.news_seed) for e in scenarios]
    scores = [Scores(e.year) for e in scenarios]
    poll_totals = [sum(map(len, e.polls.values())) for e in scenarios]
    train_prior = optimizer is not None and settings.prior_weight > 0
    train_news = optimizer is not None and settings.news_weight > 0
    # Elections in a batch can reach their respective window boundaries on different dates.
    for group in zip_longest(*(time_windows(e, settings) for e in scenarios)):
        windows = {i: span for i, span in enumerate(group) if span is not None}
        has_target = train_prior or train_news or any(end == len(scenarios[i].dates) or
                         any(start <= d < end for d in scenarios[i].polls)
                         for i, (start, end) in windows.items())
        train_window = optimizer is not None and has_target
        terms = []
        news_losses = defaultdict(list)
        with torch.set_grad_enabled(train_window):
            for offset in range(max(end - start for start, end in windows.values())):
                active = [(i, start + offset) for i, (start, end) in windows.items() if start + offset < end]
                values = torch.stack([scenarios[i].economy[d] for i, d in active])
                economy = dict(zip(model.observation_config.economic_columns, values.unbind(1)))
                articles = [scenarios[i].articles_on(d) for i, d in active]
                prior = _batched([states[i] for i, _ in active])
                outputs = model(prior, articles, economy, generator=[news_rngs[i] for i, _ in active],
                                detach_reconstruction_input=train_prior, reconstruct_news=train_news)
                reconstructed, daily = outputs[:2]
                if train_news:
                    for row, loss in outputs[2].items():
                        election_index, _ = active[row]
                        news_losses[election_index].append(loss)
                if train_prior:
                    prior_nll = -reconstructed.log_prob(prior.sample())
                    for loss, (i, _) in zip(prior_nll, active):
                        daily_term = loss / len(scenarios[i].dates)
                        scores[i].mean_prior_nll += daily_term.detach().item()
                        terms.append(settings.prior_weight * daily_term)
                for row, (i, d) in enumerate(active):
                    scenario = scenarios[i]
                    state = _row(daily, row)
                    polls = scenario.polls.get(d, ())
                    training_polls = []
                    for shares in polls:
                        y, noise = poll_observation(torch.tensor([shares], dtype=torch.float64),
                                                    moe95_pp=settings.poll_moe95_pp,
                                                    boundary_other_pct=settings.boundary_other_pct)
                        loss = poll_nll(state, y, noise).squeeze(0)
                        scores[i].poll_sum += loss.detach().item()
                        scores[i].poll_count += 1
                        if train_window and settings.poll_weight:
                            terms.append(settings.poll_weight * loss / poll_totals[i])
                        if optimizer is None:
                            state = model.correct_with_poll(state, y, noise)
                        else:
                            training_polls.append((y, noise))
                    # Score all training polls before making one draw for the whole day.
                    if training_polls and torch.rand(()).item() < settings.poll_correction_prob:
                        for y, noise in training_polls:
                            state = model.correct_with_poll(state, y, noise)
                    if d == len(scenario.dates) - 1:
                        target = shares_to_state(reference.new_tensor([scenario.outcome_shares]))
                        loss = outcome_nll(state, target).squeeze(0)
                        scores[i].outcome = loss.detach().item()
                        if optimizer is None:
                            dem, rep = scenario.outcome_shares
                            predicted = mean_two_party_share(state).item()
                            scores[i].two_party_vote_error_pp = 100 * abs(predicted - dem / (dem + rep))
                        if train_window and settings.outcome_weight:
                            terms.append(settings.outcome_weight * loss)
                    if report_day is not None:
                        report_day(scenario.year, scenario.dates[d], len(polls), state)
                    states[i] = state
            for i, losses in news_losses.items():
                start, end = windows[i]
                # Average valid news days within the window, preserving election-level loss weights.
                contribution = torch.stack(losses).mean() * ((end - start) / len(scenarios[i].dates))
                scores[i].news_loss += contribution.detach().item()
                terms.append(settings.news_weight * contribution)
            if terms:
                window_loss = torch.stack(terms).sum() / len(scenarios)
                if not torch.isfinite(window_loss):
                    raise FloatingPointError(f"Nonfinite loss in election windows {windows}.")
                optimizer.zero_grad(set_to_none=True)
                window_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.dts.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
        for i in windows:
            states[i] = states[i].detach()
    if not all(math.isfinite(s.objective(settings)) for s in scores):
        raise FloatingPointError(f"Nonfinite loss in election batch {[s.year for s in scores]}.")
    return scores
