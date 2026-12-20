# Official Linux/amd64 image: Ubuntu 22.04, CUDA 12.8.1, cuDNN 9,
# and PyTorch 2.9.1. The digest pins the verified image rather than a mutable tag.
FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /workspace

COPY requirements.txt ./
# Preserve the CUDA-enabled PyTorch supplied by the official base image.
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip check \
    && python -c "import torch; assert torch.__version__.split('+')[0] == '2.9.1', torch.__version__; assert torch.version.cuda == '12.8', torch.version.cuda"

COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
COPY tests ./tests
COPY dataset/synthetic/news.jsonl ./dataset/synthetic/news.jsonl

# GPU access is enabled at runtime: docker run --rm --gpus all IMAGE
CMD ["python", "-m", "scripts.check_dts"]
