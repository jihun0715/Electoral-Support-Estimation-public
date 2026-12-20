#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
exec docker build --platform linux/amd64 -t electoral-dts .
