#!/bin/bash
# Mac でビルドして GitHub Releases の fw-v<FW_VERSION> に置く (Pi は raspi/tools/flash_mks.sh で落として書く)。
# FW_VERSION (src/protocol.h) を上げて, コミットと push を済ませてから実行する。
set -euo pipefail
cd "$(dirname "$0")"
VER=$(sed -n 's/^#define FW_VERSION *\([0-9]*\).*/\1/p' src/protocol.h)
[ -z "$(git status --porcelain .)" ] || { echo "firmware/ にコミットしていない変更がある"; exit 1; }
PIO=$(command -v pio || echo ~/.platformio/penv/bin/pio)
"$PIO" run
B=.pio/build/mks_esp32_foc
OUT=$(mktemp -d); trap 'rm -rf "$OUT"' EXIT
cp $B/bootloader.bin $B/partitions.bin $B/firmware.bin "$OUT/"
cp ~/.platformio/packages/framework-arduinoespressif32/tools/partitions/boot_app0.bin "$OUT/"
(cd "$OUT" && shasum -a 256 *.bin > SHA256SUMS)
tar czf "$OUT/twin_fw_v$VER.tar.gz" -C "$OUT" bootloader.bin partitions.bin boot_app0.bin firmware.bin SHA256SUMS
COMMIT=$(git rev-parse --short HEAD)
gh release create "fw-v$VER" "$OUT/twin_fw_v$VER.tar.gz" --target "$(git rev-parse HEAD)" --latest=false \
  --title "TWIN MKS firmware v$VER" \
  --notes "MKS ESP32 FOC のファーム v$VER (ソース $COMMIT)。Pi で \`raspi/tools/flash_mks.sh\` を実行すると落として書く。"
