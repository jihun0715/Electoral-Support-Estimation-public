"""Condition a latent electoral-support GMM on one day's news and economy."""

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.DTs import DistributionTransformer, GMM

from .news_filter import NewsFilterConfig
from .observation import FrozenQwenEncoder, ObservationConfig
from .poll import correct_with_poll as gaussian_poll_update


class ElectoralSupportModel(nn.Module):
    """One filter update per batch item. The caller supplies the latent prior."""

    correct_with_poll = staticmethod(gaussian_poll_update)

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.observation_config = ObservationConfig(**config["observation"])
        self.news_filter = NewsFilterConfig(**config.get("news_filter", {}))
        self.register_buffer("_prompt_vector", None, persistent=False)
        self.dts = DistributionTransformer(**self.observation_config.dt_kwargs(config["model"]))
        self.text_encoder = FrozenQwenEncoder(self.observation_config)

    @property
    def article_limit(self) -> int | None:
        if self.observation_config.news_aggregation == "random_article":
            return 1
        return self.observation_config.max_articles_per_day

    def select_news(self, candidates: Sequence[str], generator: torch.Generator | None = None):
        """Keep accepted texts and any vectors already computed for this day."""
        if isinstance(candidates, str):
            raise TypeError("Pass a sequence of article texts for each day, e.g. [[text]].")
        texts = [text for text in candidates if text.strip()]
        limit = self.article_limit
        order = range(len(texts))
        if limit is not None and len(texts) > limit:
            order = torch.randperm(len(texts), generator=generator, device="cpu").tolist()

        document = self.observation_config.news_aggregation == "daily_document"
        if not self.news_filter.enabled:
            return [(texts[i], None if document else self.text_encoder([texts[i]])[0])
                    for i in sorted(order[:limit])]

        if texts and self._prompt_vector is None:
            self._prompt_vector = self.text_encoder([self.news_filter.prompt])[0].float()
        accepted = {}
        for i in order:
            vector = self.text_encoder([texts[i]])[0].float()
            score = F.cosine_similarity(vector, self._prompt_vector, dim=0)
            if (score.clamp(-1, 1) >= self.news_filter.threshold).item():
                accepted[i] = (texts[i], vector)
                if len(accepted) == limit:
                    break
        return [accepted[i] for i in sorted(accepted)] if document else list(accepted.values())

    def aggregate_news(self, selected) -> Tensor:
        if not selected:
            return next(self.dts.parameters()).new_zeros(self.observation_config.embedding_dim)
        texts, vectors = zip(*selected)
        if self.observation_config.news_aggregation == "daily_document" and (len(texts) > 1 or vectors[0] is None):
            return self.text_encoder(["\n\n".join(texts)])[0]
        return torch.stack(vectors).float().mean(0)

    def _news_for_day(self, candidates: Sequence[str], generator: torch.Generator | None) -> Tensor:
        return self.aggregate_news(self.select_news(candidates, generator))

    def encode_observation(
        self, articles_by_day: Sequence[Sequence[str]], economy: Mapping[str, Tensor],
        *, generator: torch.Generator | Sequence[torch.Generator] | None = None,
    ) -> Tensor:
        """Return [batch, 1, embedding_dim + economic_columns] in DT dtype/device.

        Encode one document at a time and pool within each day. A day with no
        text contributes a zero embedding and its actual economic values.
        The optional CPU generator controls the draw when a day exceeds its article limit.
        Each enabled economic series has shape [batch] in the same day order.
        """
        batch = len(articles_by_day)
        if not batch or isinstance(articles_by_day, str):
            raise ValueError("Expected a nonempty batch of days.")
        reference = next(self.dts.parameters())
        columns = []
        for name in self.observation_config.economic_columns:
            values = economy[name].to(reference)
            if values.shape != (batch,) or not torch.isfinite(values).all():
                raise ValueError(f"{name} must contain one finite value per day (shape [{batch}]).")
            columns.append(values)
        numeric = torch.stack(columns, dim=-1)

        embeddings = torch.stack([
            self._news_for_day(texts, generator[i] if isinstance(generator, Sequence) else generator)
            for i, texts in enumerate(articles_by_day)
        ])
        return torch.cat((embeddings.to(reference), numeric), dim=-1).unsqueeze(1)

    def forward(
        self,
        prior: GMM | Tensor,
        articles_by_day: Sequence[Sequence[str]],
        economy: Mapping[str, Tensor],
        *,
        generator: torch.Generator | Sequence[torch.Generator] | None = None,
        detach_reconstruction_input: bool = False,
        reconstruct_news: bool = False,
    ) -> tuple[GMM, GMM] | tuple[GMM, GMM, dict[int, Tensor]]:
        """Update the GMM and optionally score reconstruction of the news used in this update."""
        if isinstance(prior, GMM) and prior.loc.size(1) != self.dts.num_components:
            raise ValueError(f"The prior must have the configured {self.dts.num_components} components.")
        measurement = self.encode_observation(articles_by_day, economy, generator=generator)
        target = measurement[:, 0, :self.observation_config.embedding_dim] if reconstruct_news else None
        return self.dts(prior, {"measurement": measurement}, detach_reconstruction_input=detach_reconstruction_input,
                        news_target=target)

    def correct_with_news(
        self, prior: GMM, articles_by_day: Sequence[Sequence[str]], economy: Mapping[str, Tensor],
        *, generator: torch.Generator | Sequence[torch.Generator] | None = None,
    ) -> GMM:
        """Apply the learned daily correction and return the updated mixture."""
        _, posterior = self(prior, articles_by_day, economy, generator=generator)
        return posterior
