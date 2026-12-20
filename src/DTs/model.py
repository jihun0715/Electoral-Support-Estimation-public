"""Distribution Transformer adapted from George Whittle's MIT-licensed code.

The component geometry and decoder architecture follow
``GWhittle110/distribution-transformers``.  Both returned mixtures use the same
learned component decoder; the first reconstructs the prior and the second
conditions its component tokens on the supplied observation tokens.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .mixture import GMM


def _mlp(n_in: int, hidden_dim: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, n_out))


class _ComponentEmbedding(nn.Module):
    """Map (weight, location, log-Cholesky) to and from component tokens."""

    def __init__(self, state_dim: int, d_model: int, hidden_dim: int, news_embedding_dim: int | None = None) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.feature_dim = 1 + state_dim + state_dim * (state_dim + 1) // 2
        self.encoder = _mlp(self.feature_dim, hidden_dim, d_model)
        self.decoder = _mlp(d_model, hidden_dim, self.feature_dim)
        self.news_decoder = _mlp(d_model, hidden_dim, news_embedding_dim) if news_embedding_dim is not None else None
        rows, cols = torch.tril_indices(state_dim, state_dim, offset=-1)
        self.register_buffer("lower_rows", rows, persistent=False)
        self.register_buffer("lower_cols", cols, persistent=False)
        self.register_buffer("lower_flat_indices", rows * state_dim + cols, persistent=False)

    def forward(self, mixture: GMM) -> Tensor:
        weights = mixture.weights / mixture.weights.sum(dim=-1, keepdim=True)
        eps = torch.finfo(weights.dtype).eps
        weight_logits = torch.logit(weights.clamp(min=eps, max=1.0 - eps))
        log_diag = mixture.scale_tril.diagonal(dim1=-2, dim2=-1).log()
        off_diag = mixture.scale_tril[..., self.lower_rows, self.lower_cols]
        features = torch.cat((weight_logits.unsqueeze(-1), mixture.loc, log_diag, off_diag), dim=-1)
        return self.encoder(features)

    def decode(self, tokens: Tensor) -> GMM:
        features = self.decoder(tokens)
        d = self.state_dim
        # Equivalent to sigmoid followed by normalization, without underflow
        # when every unnormalized component weight is very small.
        weights = torch.softmax(F.logsigmoid(features[..., 0]), dim=-1)
        loc = features[..., 1 : 1 + d]
        scale_features = features[..., 1 + d :]
        diag = scale_features[..., :d].clamp(-11.0, 14.0).exp() + 1e-6
        off_diag = scale_features[..., d:]
        indices = self.lower_flat_indices.expand(off_diag.shape)
        lower_flat = off_diag.new_zeros((*off_diag.shape[:-1], d * d)).scatter(-1, indices, off_diag)
        scale_tril = lower_flat.reshape((*off_diag.shape[:-1], d, d)) + torch.diag_embed(diag)
        return GMM(weights, loc, scale_tril)

    def news_reconstruction_loss(self, tokens: Tensor, target: Tensor) -> dict[int, Tensor]:
        """One cosine distance per batch row with a nonzero news embedding."""
        if self.news_decoder is None:
            raise ValueError("News reconstruction requires a configured news_decoder.")
        target = target.detach()
        rows = target.ne(0).any(dim=-1).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return {}
        predicted = self.news_decoder(tokens[rows].mean(dim=1))
        losses = 1 - F.cosine_similarity(predicted.float(), target[rows].float(), dim=-1)
        return dict(zip(rows.tolist(), losses.unbind()))


class DistributionTransformer(nn.Module):
    """Condition a GMM prior on a set of modality-specific observations.

    Args:
        state_dim: Number of coordinates of the modeled random variable.
        observation_dims: Feature width of each observation modality.
        num_components: Number of component heads for a parameter-vector prior. GMM priors preserve their input count.
        d_model: Transformer token width, divisible by ``nhead``.
        nhead: Number of attention heads.
        num_layers: Number of decoder layers.
        dim_feedforward: Transformer feed-forward width.
        dropout: Dropout probability.
        hidden_dim: Hidden width of the embedding and decoding MLPs.
        activation: Decoder feed-forward activation ("relu" or "gelu").
        prior_param_dim: Optional parameter-vector prior width. Such priors
            are converted to component tokens by separate learned heads.
        news_embedding_dim: Output width of the optional daily news reconstruction head.

    Mixture inputs have shapes ``[B, K]``, ``[B, K, D]``, and
    ``[B, K, D, D]``. Parameter-vector priors have shape ``[B, P]``.
    Each supplied observation has shape ``[B, T, F]``. Modalities may be
    omitted, but at least one observation token must remain. There are no
    positional embeddings or causal attention masks.
    """

    def __init__(
        self,
        state_dim: int,
        observation_dims: dict[str, int],
        num_components: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        hidden_dim: int,
        prior_param_dim: int | None = None,
        activation: str = "relu",
        news_embedding_dim: int | None = None,
    ) -> None:
        super().__init__()
        dimensions = (state_dim, num_components, d_model, nhead, num_layers, dim_feedforward, hidden_dim)
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in dimensions):
            raise ValueError("Model dimensions and layer counts must be positive integers.")
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead.")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must lie between 0 and 1.")
        if not observation_dims or any(
            not isinstance(width, int) or isinstance(width, bool) or width <= 0
            for width in observation_dims.values()
        ):
            raise ValueError("observation_dims must contain positive integer feature widths.")
        if prior_param_dim is not None and (
            not isinstance(prior_param_dim, int) or isinstance(prior_param_dim, bool) or prior_param_dim <= 0
        ):
            raise ValueError("prior_param_dim must be a positive integer or None.")

        self.state_dim = state_dim
        self.num_components = num_components
        self.observation_dims = dict(observation_dims)
        self.prior_param_dim = prior_param_dim
        self.component_embedding = _ComponentEmbedding(state_dim, d_model, hidden_dim, news_embedding_dim)
        self.observation_embeddings = nn.ModuleDict(
            {name: _mlp(width, hidden_dim, d_model) for name, width in observation_dims.items()}
        )

        self.prior_parameter_encoder = (
            _mlp(prior_param_dim, hidden_dim, d_model) if prior_param_dim is not None else None
        )
        self.prior_component_heads = nn.ModuleList(
            [_mlp(d_model, hidden_dim, d_model) for _ in range(num_components)]
            if prior_param_dim is not None
            else []
        )

        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation.lower(),
            batch_first=True,
        )
        self.conditional_transformer = nn.TransformerDecoder(layer, num_layers=num_layers)
        # Match the upstream initialization: cross-attention remains active.
        for decoder_layer in self.conditional_transformer.layers:
            nn.init.zeros_(decoder_layer.linear2.weight)
            nn.init.zeros_(decoder_layer.linear2.bias)
            nn.init.zeros_(decoder_layer.self_attn.out_proj.weight)
            nn.init.zeros_(decoder_layer.self_attn.out_proj.bias)

    def _embed_prior(self, prior: GMM | Tensor) -> Tensor:
        if isinstance(prior, Tensor):
            if self.prior_parameter_encoder is None:
                raise TypeError("Tensor priors require prior_param_dim at construction.")
            if prior.ndim != 2 or prior.shape[-1] != self.prior_param_dim:
                raise ValueError("Parameter priors must have shape [B, prior_param_dim].")
            if not prior.is_floating_point() or not torch.isfinite(prior).all():
                raise ValueError("Prior parameters must be finite floating-point values.")
            embedded = self.prior_parameter_encoder(prior)
            return torch.stack([head(embedded) for head in self.prior_component_heads], dim=1)
        if not isinstance(prior, GMM):
            raise TypeError("prior must be a GMM or a parameter Tensor.")
        if prior.loc.ndim != 3:
            raise ValueError("GMM locations must have shape [B, K, D].")
        batch, components, dim = prior.loc.shape
        if components < 1 or dim != self.state_dim:
            raise ValueError("Expected a nonempty GMM with the configured state dimension.")
        if prior.weights.shape != (batch, components) or prior.scale_tril.shape != (batch, components, dim, dim):
            raise ValueError("GMM weights or Cholesky factors have incompatible shapes.")
        for value in (prior.weights, prior.loc, prior.scale_tril):
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError("GMM parameters must be finite floating-point values.")
            if value.device != prior.loc.device or value.dtype != prior.loc.dtype:
                raise ValueError("All GMM parameters must have the same device and dtype.")
        if (prior.weights < 0).any() or (prior.weights.sum(dim=-1) <= 0).any():
            raise ValueError("GMM weights must be nonnegative with a positive sum.")
        if (prior.scale_tril.diagonal(dim1=-2, dim2=-1) <= 0).any():
            raise ValueError("Cholesky factors must have positive diagonal entries.")
        if not torch.equal(prior.scale_tril, prior.scale_tril.tril()):
            raise ValueError("scale_tril must be lower triangular.")
        return self.component_embedding(prior)

    def forward(
        self, prior: GMM | Tensor, observations: dict[str, Tensor], *,
        detach_reconstruction_input: bool = False, news_target: Tensor | None = None,
    ) -> tuple[GMM, GMM] | tuple[GMM, GMM, dict[int, Tensor]]:
        """Return both mixtures and, when a target is supplied, its news reconstruction losses."""
        component_tokens = self._embed_prior(prior)
        unknown = observations.keys() - self.observation_dims.keys()
        if unknown:
            raise ValueError(f"Unknown observation modalities: {sorted(unknown)}")
        observation_tokens = []
        for name, embedding in self.observation_embeddings.items():
            if name not in observations:
                continue
            values = observations[name]
            if not isinstance(values, Tensor) or values.ndim != 3:
                raise ValueError(f"{name} observations must have shape [B, T, F].")
            if values.shape[0] != component_tokens.shape[0] or values.shape[-1] != self.observation_dims[name]:
                raise ValueError(f"{name} observations have an incompatible batch or feature dimension.")
            if values.device != component_tokens.device or not values.is_floating_point():
                raise ValueError("Expected floating-point observations on the prior device.")
            if not torch.isfinite(values).all():
                raise ValueError("Observation features must be finite.")
            if values.shape[1]:
                observation_tokens.append(embedding(values))
        if not observation_tokens:
            raise ValueError("At least one observation token is required.")
        memory = torch.cat(observation_tokens, dim=1)
        posterior_tokens = self.conditional_transformer(component_tokens, memory, tgt_is_causal=False)
        reconstruction_tokens = component_tokens
        if detach_reconstruction_input:
            # Reuse the validated prior, keeping the posterior's temporal gradients intact.
            embed = self.component_embedding if isinstance(prior, GMM) else self._embed_prior
            reconstruction_tokens = embed(prior.detach())
        mixtures = (self.component_embedding.decode(reconstruction_tokens),
                    self.component_embedding.decode(posterior_tokens))
        if news_target is not None:
            return (*mixtures, self.component_embedding.news_reconstruction_loss(posterior_tokens, news_target))
        return mixtures
