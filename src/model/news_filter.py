"""Screen individual news articles with the same frozen encoder used by the DT."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NewsFilterConfig:
    enabled: bool = False  # Checkpoints predating article filtering.
    prompt: str = ""
    threshold: float = 0.0

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("news_filter.enabled must be a boolean.")
        if not isinstance(self.prompt, str) or (self.enabled and not self.prompt.strip()):
            raise ValueError("news_filter.prompt must be text and nonempty when filtering is enabled.")
        if type(self.threshold) not in (int, float) or not -1 <= self.threshold <= 1:
            raise ValueError("news_filter.threshold must be a finite cosine similarity in [-1, 1].")
