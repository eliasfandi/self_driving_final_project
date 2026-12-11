FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 \
    NAVSIM_DEVKIT_ROOT=/opt/recogdrive NAVSIM_EXP_ROOT=/results \
    OPENSCENE_DATA_ROOT=/data NUPLAN_MAPS_ROOT=/data/maps \
    NUPLAN_MAP_VERSION=nuplan-maps-v1.0 HF_HOME=/models/hf-cache
RUN apt-get update && apt-get install -y --no-install-recommends git wget unzip build-essential libgl1 libglib2.0-0 libgdal-dev && rm -rf /var/lib/apt/lists/*
ARG RECOGDRIVE_REV=5831ee83c7a6a40bf6919715b96b0e9ba2b48335
RUN git clone https://github.com/xiaomi-research/recogdrive.git /opt/recogdrive && cd /opt/recogdrive && git checkout "$RECOGDRIVE_REV"
WORKDIR /opt/recogdrive
# Upstream does not pin these. guppy3 3.1.2 does not build on Python 3.11.
RUN sed -i 's/^guppy3==3.1.2$/guppy3==3.1.5/' /opt/recogdrive/requirements.txt \
 && printf 'torch==2.4.0\ntorchvision==0.19.0\nnumpy==1.26.4\ntransformers==4.51.2\npytorch-lightning==2.4.0\ntimm==1.0.15\ndiffusers==0.32.2\n' > /opt/constraints.txt \
 && pip install -c /opt/constraints.txt -e . transformers==4.51.2 accelerate==1.6.0 sentencepiece einops ninja packaging huggingface_hub==0.30.2 \
 && pip install --no-deps torchao==0.5.0
RUN TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0" MAX_JOBS=4 pip install flash-attn==2.7.4.post1 --no-build-isolation
COPY scripts /app/scripts
ENV PYTHONPATH=/opt/recogdrive
WORKDIR /app
ENTRYPOINT ["python", "/app/scripts/pipeline.py"]
CMD ["--help"]
