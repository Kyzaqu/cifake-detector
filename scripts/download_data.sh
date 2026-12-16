#!/usr/bin/env bash
# Download CIFAKE from Kaggle into data/cifake/{train,test}/{REAL,FAKE}.
# Needs a Kaggle API token: https://www.kaggle.com/settings -> "Create New Token",
# saved as ~/.kaggle/kaggle.json (chmod 600), or KAGGLE_USERNAME / KAGGLE_KEY env vars.
set -euo pipefail
mkdir -p data
kaggle datasets download -d birdy654/cifake-real-and-ai-generated-synthetic-images -p data
unzip -q -o data/cifake-real-and-ai-generated-synthetic-images.zip -d data/cifake
# Some archive versions wrap everything in one extra folder; flatten it if so.
if [ ! -d data/cifake/train ]; then
  inner=$(find data/cifake -mindepth 2 -maxdepth 2 -type d -name train | head -1)
  [ -n "$inner" ] && mv "$(dirname "$inner")"/* data/cifake/
fi
ls data/cifake/train data/cifake/test
