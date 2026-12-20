"""Exercise a prior/observation update on a synthetic batch."""

import argparse
from pathlib import Path

import torch
import yaml

from src.DTs import DistributionTransformer, GMM
from src.model import ObservationConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/model.yaml"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    config = settings["model"]
    if "observation" in settings:
        config = ObservationConfig(**settings["observation"]).dt_kwargs(config)

    device = torch.device(args.device)
    torch.manual_seed(42)
    model = DistributionTransformer(**config).to(device)
    b, k, d = 8, config["num_components"], config["state_dim"]

    means = torch.randn(b, k, d, device=device)
    prior = GMM(
        weights=torch.full((b, k), 1 / k, device=device),
        loc=means,
        scale_tril=torch.eye(d, device=device).expand(b, k, d, d),
    )
    if config.get("prior_param_dim") is None:
        state = prior.sample()
    else:
        # A vector parameterises the mean of a synthetic unit-covariance Gaussian.
        prior = torch.randn(b, config["prior_param_dim"], device=device)
        mean = prior[:, :1].expand(b, d)
        state = mean + torch.randn_like(mean)

    observations = {}
    for name, width in config["observation_dims"].items():
        projection = torch.randn(d, width, device=device) / d**0.5
        observations[name] = (state @ projection).unsqueeze(1) + torch.randn(
            b, 3, width, device=device
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    reconstructed, posterior = model(prior, observations)
    loss = -(reconstructed.log_prob(state) + posterior.log_prob(state)).mean()
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
    optimizer.step()
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    print(f"DT update OK | {device_name} | posterior {tuple(posterior.loc.shape)} | NLL {loss.item():.4f}")


if __name__ == "__main__":
    main()
