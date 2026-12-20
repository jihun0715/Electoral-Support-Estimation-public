#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
# Create the bind source as the host user before Docker starts.
container_home_dir="${XDG_CACHE_HOME:-$HOME/.cache}/electoral-dts/home"
mkdir -p "$container_home_dir/.cache/huggingface" || exit 1

exec docker run --rm -it --platform linux/amd64 \
    --user "$(id -u):$(id -g)" --gpus all \
    -v "$container_home_dir:/home/electoral" \
    -e HOME=/home/electoral \
    -e XDG_CACHE_HOME=/home/electoral/.cache \
    -e HF_HOME=/home/electoral/.cache/huggingface \
    "$@" -v "$PWD:/workspace" electoral-dts bash
