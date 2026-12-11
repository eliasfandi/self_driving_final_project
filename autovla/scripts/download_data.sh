#!/usr/bin/env bash
set -euo pipefail
# The upstream scripts extract into the current directory.
stage=/data/download-staging
mkdir -p "$stage" /data/navsim_logs /data/sensor_blobs
cd "$stage"
if [[ ! -d /data/maps ]]; then
  if [[ ! -d dataset/nuplan/maps ]]; then
    bash /opt/autovla/navsim/download/download_maps.sh
  fi
  mv dataset/nuplan/maps /data/maps
fi
if [[ -e /data/navsim_logs/test && -e /data/sensor_blobs/test ]]; then
  echo 'Test data is already there'
  exit 0
fi
bash /opt/autovla/navsim/download/download_test.sh
mv test_navsim_logs /data/navsim_logs/test
mv test_sensor_blobs /data/sensor_blobs/test
