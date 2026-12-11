#!/bin/bash
# One-time setup: download the official Real-ESRGAN checkpoints and the upstream sample images.
#   MODEL_DIR  (default ~/models/real-esrgan)        -> REAL_ESRGAN_MODEL_DIR for the tests
#   UPSTREAM   (default /tmp/upstream/Real-ESRGAN)    -> inputs/ = REAL_ESRGAN_INPUT_DIR for the tests
set -euo pipefail
MODEL_DIR=${MODEL_DIR:-$HOME/models/real-esrgan}
UPSTREAM=${UPSTREAM:-/tmp/upstream/Real-ESRGAN}
REL=https://github.com/xinntao/Real-ESRGAN/releases/download
mkdir -p "$MODEL_DIR"
while read -r md5 tag name; do
  f="$MODEL_DIR/$name.pth"
  [ -s "$f" ] || curl -fsSL -o "$f" "$REL/$tag/$name.pth"
  echo "$md5  $f" | md5sum -c -
done <<'LIST'
99ec365d4afad750833258a1a24f44ca v0.1.0 RealESRGAN_x4plus
f2a8176bb1c58ede774b27bdfebbf2c7 v0.2.1 RealESRGAN_x2plus
d58ce384064ec1591c2ea7b79dbf47ba v0.2.2.4 RealESRGAN_x4plus_anime_6B
91a7644643c884ee00737db24e478156 v0.2.5.0 realesr-general-x4v3
022f0b7f79ceb1ae1ad245d0296a27c7 v0.2.5.0 realesr-animevideov3
LIST
# sample images (BSD-3), pinned to the commit used for the results in README
if [ ! -d "$UPSTREAM/inputs" ]; then
  git clone -q https://github.com/xinntao/Real-ESRGAN.git "$UPSTREAM"
  git -C "$UPSTREAM" checkout -q a4abfb2979a7bbff3f69f58f58ae324608821e27
fi
ls "$UPSTREAM/inputs"
