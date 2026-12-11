#!/usr/bin/env bash
set -euo pipefail
# DriveVLA reads the released VQ codes instead of camera images, so we only need
# the maps and logs here.
stage=/data/download-staging
mkdir -p "$stage" /data/navsim_logs /data/sensor_blobs/test
cd "$stage"
if [[ ! -d /data/maps ]]; then
  bash /opt/drivevla/inference/navsim/navsim/download/download_maps.sh
  mv maps /data/maps
fi
if [[ -e /data/navsim_logs/test ]]; then
  echo 'Test logs are already there'
  exit 0
fi
wget -q https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_test.tgz
tar -xzf openscene_metadata_test.tgz
rm openscene_metadata_test.tgz
mv openscene-v1.1/meta_datas /data/navsim_logs/test
rm -rf openscene-v1.1
