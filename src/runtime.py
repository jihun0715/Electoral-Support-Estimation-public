"""Shared command-line configuration and atomic result files."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import yaml


def read_yaml(path) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def cli_config(filename: str, description: str) -> dict:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=Path("configs") / filename)
    return read_yaml(parser.parse_args().config)


def device_for(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


@contextmanager
def atomic_output(path, *, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if binary else {"encoding": "utf-8", "newline": ""}
    file = NamedTemporaryFile(mode="wb" if binary else "w", dir=path.parent, delete=False, **options)
    temporary = Path(file.name)
    try:
        with file:
            yield file
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
