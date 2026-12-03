#!/usr/bin/env bash
# Fetch the Wuji Hand models (wuji-description, MIT) at the two tags the code pins, and check the MJCF hashes.
#   bash scripts/fetch_assets.sh            # into ./assets (or $IMAGIDEX_ASSETS)
# Hand 2.1 (v2026.10.12) is the simulated hand; the references were retargeted to the beta1 hand (v2026.9.11) and are
# moved into the 2.1 wrist frame at load time (imagidex.hand), which needs both MJCFs.
set -euo pipefail
cd "$(dirname "$0")/.."
ASSETS=${IMAGIDEX_ASSETS:-$PWD/assets}
REPO=https://github.com/wuji-technology/wuji-description
mkdir -p "$ASSETS"

fetch() {  # fetch <tag> <mjcf relative path> <sha256>
  local tag=$1 rel=$2 sha=$3 dir="$ASSETS/wuji-description-$1"
  if [ ! -f "$dir/$rel" ]; then
    rm -rf "$dir"
    git clone --quiet --depth 1 --branch "$tag" "$REPO" "$dir"
  fi
  local got
  got=$(sha256sum "$dir/$rel" | cut -d' ' -f1)
  if [ "$got" != "$sha" ]; then
    echo "hash mismatch for $dir/$rel: $got, expected $sha" >&2
    exit 1
  fi
  echo "ok  $dir/$rel"
}

fetch v2026.10.12 hand2/hand2_1/body/mjcf/right.xml 01bb56ab5144545b5cd9e9202381e7859f4e78a28dfe57132f67a31d753aeabd
fetch v2026.9.11 hand2/hand2_beta1/body/mjcf/right.xml ee860215e6ae0b2f6ded7fa69d3b7ced36ab6d8a72aace99d20259aa78dc1742
