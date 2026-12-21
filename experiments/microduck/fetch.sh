#!/usr/bin/env bash
# Run with bash. Never overwrite an existing asset tree.
set -euo pipefail
dest=${1:?Pass the directory for external assets}
mkdir -p "$dest/upstream"
cd "$dest"
asset() {
  local name=$1 url=$2 sum=$3 path="upstream/$1"
  if [[ ! -e "$path" ]]; then
    curl -fLSs --retry 3 "$url" -o "$path.part"
    printf "%s  %s\n" "$sum" "$path.part" | sha256sum -c -
    mv "$path.part" "$path"
  fi
  printf "%s  %s\n" "$sum" "$path" | sha256sum -c -
}
asset microduck_rl.tar.gz https://codeload.github.com/pollen-robotics/microduck_rl/tar.gz/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf 328f43d26fb426e97a81d6445f0582adb652260d1f0c0503830be99706f83a0b
asset bam.tar.gz https://codeload.github.com/Rhoban/bam/tar.gz/7aa9bb8c2d6d926fb60972e3de121893a3d7d6ec 46fb7ecf4b4fe254f24b6bd6cc886b698739a2ac35f07192c0dbd22355185bf6
asset velstand.onnx https://huggingface.co/pollen-robotics/microduck-policies/resolve/v10/velstand.onnx ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a
for name in microduck_rl bam;do
  if [[ ! -d "$name" ]];then
    tmp=$(mktemp -d .asset-XXXXXX)
    tar -xzf "upstream/$name.tar.gz" --strip-components=1 -C "$tmp"
    mv "$tmp" "$name"
  fi
done
