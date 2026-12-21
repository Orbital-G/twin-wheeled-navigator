#!/bin/bash
# MKS ESP32 FOC にファームを書く (Pi で)。GitHub Releases の fw-v<版> から落として, 見つかった MKS 全部に書く。
# 股関節の原点 (電気角) と左右の設定 (不揮発メモリ) は消さない。
#   raspi/tools/flash_mks.sh                     # 版は firmware/mks_esp32_foc/src/protocol.h の FW_VERSION, ポートは /dev/ttyUSB*
#   raspi/tools/flash_mks.sh 3 /dev/ttyUSB0      # 版とポートを指定
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
VER=${1:-$(sed -n 's/^#define FW_VERSION *\([0-9]*\).*/\1/p' "$ROOT/firmware/mks_esp32_foc/src/protocol.h")}
[ $# -gt 0 ] && shift
if [ $# -gt 0 ]; then PORTS=("$@"); else PORTS=(/dev/ttyUSB*); fi
[ -e "${PORTS[0]}" ] || { echo "MKS が見つからない (${PORTS[*]})"; exit 1; }
ESPTOOL=$(command -v esptool || command -v esptool.py) || { echo "先に: sudo apt install -y esptool"; exit 1; }

DIR=$(mktemp -d); trap 'rm -rf "$DIR"' EXIT
URL=https://github.com/Orbital-G/twin-wheeled-navigator/releases/download/fw-v$VER/twin_fw_v$VER.tar.gz
echo "ファーム v$VER: $URL"
curl -fsSL "$URL" | tar xz -C "$DIR"
(cd "$DIR" && sha256sum -c --quiet SHA256SUMS)

if systemctl is-active -q twin.service 2>/dev/null; then
  sudo systemctl stop twin.service
  echo "twin.service を止めた (終わったら sudo systemctl start twin)"
fi
for p in "${PORTS[@]}"; do
  echo "== $p"
  "$ESPTOOL" --chip esp32 --port "$p" --baud 921600 write_flash \
    0x1000 "$DIR/bootloader.bin" 0x8000 "$DIR/partitions.bin" 0xe000 "$DIR/boot_app0.bin" 0x10000 "$DIR/firmware.bin"
done
echo "書けた。確かめる: python3 raspi/tools/check_mks.py   (fw=$VER と出る)"
