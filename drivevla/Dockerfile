FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 \
    NAVSIM_DEVKIT_ROOT=/opt/drivevla/inference/navsim/navsim \
    NAVSIM_EXP_ROOT=/results OPENSCENE_DATA_ROOT=/data \
    NUPLAN_MAPS_ROOT=/data/maps NUPLAN_MAP_VERSION=nuplan-maps-v1.0 \
    HF_HOME=/models/hf-cache DRIVEVLA_ROOT=/opt/drivevla PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget unzip ca-certificates build-essential \
    libgl1 libglib2.0-0 libgdal-dev gdal-bin && rm -rf /var/lib/apt/lists/*
ARG MINIFORGE=Miniforge3-24.11.3-0-Linux-x86_64.sh
RUN wget -q "https://github.com/conda-forge/miniforge/releases/download/24.11.3-0/${MINIFORGE}" -O /tmp/miniforge.sh \
    && bash /tmp/miniforge.sh -b -p /opt/conda && rm /tmp/miniforge.sh
ENV PATH=/opt/conda/envs/drivevla/bin:/opt/conda/bin:$PATH
RUN conda create -y -n drivevla python=3.10 pip \
    && conda create -y -n navsim python=3.9 pip && conda clean -afy
RUN pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
COPY requirements-infer.txt /tmp/requirements-infer.txt
RUN pip install -r /tmp/requirements-infer.txt && pip install numpy==2.1.2 && pip install --no-deps torchao==0.5.0
COPY requirements-navsim.txt /tmp/requirements-navsim.txt
RUN /opt/conda/envs/navsim/bin/pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu \
    && /opt/conda/envs/navsim/bin/pip install -r /tmp/requirements-navsim.txt \
    && /opt/conda/envs/navsim/bin/pip install --no-deps "nuplan-devkit @ git+https://github.com/motional/nuplan-devkit@nuplan-devkit-v1.2" \
    && /opt/conda/envs/navsim/bin/pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu \
    && /opt/conda/envs/navsim/bin/pip install numpy==1.23.4
ARG DRIVEVLA_REV=a55766ce46ee55d9035b93816e57b8d933166482
RUN git clone https://github.com/BraveGroup/DriveVLA-W0.git /opt/drivevla \
    && cd /opt/drivevla && git checkout "$DRIVEVLA_REV" \
    && printf 'from utils.datasets import Emu3DrivingVAVADataset, Emu3SFTDataset, Emu3DrivingDataset\n' > /opt/drivevla/datasets.py \
    && /opt/conda/envs/navsim/bin/pip install --no-deps -e /opt/drivevla/inference/navsim/navsim
COPY scripts /app/scripts
ENV PYTHONPATH=/opt/drivevla:/opt/drivevla/reference/Emu3
WORKDIR /opt/drivevla
ENTRYPOINT ["python", "/app/scripts/pipeline.py"]
CMD ["--help"]
