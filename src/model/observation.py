"""Configuration and frozen document encoder for one day's observation."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


QWEN_WIDTHS = {
    "Qwen/Qwen3-Embedding-0.6B": 1024,
    "Qwen/Qwen3-Embedding-4B": 2560,
}
BASE_ECONOMIC_COLUMNS = (
    "unemployment_pct",
    "cpi_yoy_pct",
    "gasoline_cpi_yoy_pct",
    "treasury_10y_pct",
)


@dataclass(frozen=True)
class ObservationConfig:
    encoder_name: str
    embedding_dim: int
    include_claims: bool
    max_length: int
    news_aggregation: str = "random_article"  # Model configs saved before daily aggregation.
    max_articles_per_day: int | None = None  # Older multi-article checkpoints used all articles.

    def __post_init__(self) -> None:
        if self.encoder_name not in QWEN_WIDTHS:
            raise ValueError(f"encoder_name must be one of {tuple(QWEN_WIDTHS)}")
        maximum = QWEN_WIDTHS[self.encoder_name]
        if type(self.embedding_dim) is not int or not 32 <= self.embedding_dim <= maximum:
            raise ValueError(f"embedding_dim for {self.encoder_name} must be 32..{maximum}")
        if type(self.max_length) is not int or not 1 <= self.max_length <= 32768:
            raise ValueError("max_length must be an integer in 1..32768")
        if not isinstance(self.include_claims, bool):
            raise ValueError("include_claims must be a boolean")
        if self.news_aggregation not in ("article_mean", "daily_document", "random_article"):
            raise ValueError(f"Unknown news_aggregation {self.news_aggregation!r}. "
                             "Use article_mean or daily_document for daily news.")
        limit = self.max_articles_per_day
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("max_articles_per_day must be a positive integer.")

    @property
    def economic_columns(self) -> tuple[str, ...]:
        if self.include_claims:
            return (*BASE_ECONOMIC_COLUMNS, "claims_4wk_change_pct")
        return BASE_ECONOMIC_COLUMNS

    def dt_kwargs(self, model_config: dict) -> dict:
        width = self.embedding_dim + len(self.economic_columns)
        return {**model_config, "observation_dims": {"measurement": width}}


class FrozenQwenEncoder(nn.Module):
    """Last-token pooling with Matryoshka truncation and L2 normalization."""

    def __init__(self, config: ObservationConfig) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.embedding_dim = config.embedding_dim
        self.max_length = config.max_length
        self.tokenizer = AutoTokenizer.from_pretrained(config.encoder_name, padding_side="left")
        self.backbone = AutoModel.from_pretrained(config.encoder_name, dtype="auto")
        self.backbone.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        # Keep the encoder in evaluation mode when its parent enters training mode.
        return super().train(False)

    @torch.no_grad()
    def forward(self, texts: list[str]) -> Tensor:
        tokens = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(self.backbone.device)
        hidden = self.backbone(**tokens, use_cache=False).last_hidden_state
        # Left padding places every document's last real token in the final column.
        prefix = hidden[:, -1, :self.embedding_dim].float()
        return F.normalize(prefix, p=2, dim=-1)
