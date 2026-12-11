FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 \
    NAVSIM_DEVKIT_ROOT=/opt/autovla/navsim NAVSIM_EXP_ROOT=/results \
    OPENSCENE_DATA_ROOT=/data NUPLAN_MAPS_ROOT=/data/maps \
    NUPLAN_MAP_VERSION=nuplan-maps-v1.0 HF_HOME=/models/hf-cache \
    PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget unzip ca-certificates build-essential \
    libgl1 libglib2.0-0 libgdal-dev gdal-bin && rm -rf /var/lib/apt/lists/*
ARG MINIFORGE=Miniforge3-24.11.3-0-Linux-x86_64.sh
RUN wget -q "https://github.com/conda-forge/miniforge/releases/download/24.11.3-0/${MINIFORGE}" -O /tmp/miniforge.sh \
    && bash /tmp/miniforge.sh -b -p /opt/conda && rm /tmp/miniforge.sh
ENV PATH=/opt/conda/envs/autovla/bin:/opt/conda/bin:$PATH
RUN conda create -y -n autovla python=3.9 pip && conda clean -afy
RUN pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
COPY requirements-infer.txt /tmp/requirements-infer.txt
RUN pip install -r /tmp/requirements-infer.txt \
    && pip install --no-deps "nuplan-devkit @ git+https://github.com/motional/nuplan-devkit@nuplan-devkit-v1.2" \
    && pip install numpy==1.23.4 \
    && pip install --no-deps torchao==0.5.0
ARG AUTOVLA_REV=ba34eed74ce6729e7986592d0e66cbaca397b4fa
RUN git clone https://github.com/ucla-mobility/AutoVLA.git /opt/autovla \
    && cd /opt/autovla && git checkout "$AUTOVLA_REV" \
    && pip install --no-deps -e /opt/autovla -e /opt/autovla/navsim
COPY scripts /app/scripts
ENV PYTHONPATH=/opt/autovla:/opt/autovla/navsim
WORKDIR /opt/autovla
ENTRYPOINT ["python", "/app/scripts/pipeline.py"]
CMD ["--help"]
