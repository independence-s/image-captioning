#!/usr/bin/env bash
# 16-connection chunked download for pytorch model weights (single-connection is throttled).
set -u
URL="https://download.pytorch.org/models/resnet50-11ad3fa6.pth"
OUT="$HOME/.cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth"
TMP="$(mktemp -d)"
NCONN=16

SIZE=$(curl -sIL "$URL" | awk 'BEGIN{IGNORECASE=1} /^content-length:/{v=$2} END{gsub(/\r/,"",v); print v}')
[ -z "${SIZE:-}" ] && { echo "无法获取文件大小"; exit 1; }
echo "总大小: $SIZE bytes, 分 $NCONN 段"

CHUNK=$(( (SIZE + NCONN - 1) / NCONN ))
for i in $(seq 0 $((NCONN-1))); do
  START=$(( i * CHUNK ))
  END=$(( START + CHUNK - 1 ))
  [ $END -ge $SIZE ] && END=$(( SIZE - 1 ))
  (
    for attempt in 1 2 3 4 5 6 7 8; do
      curl -sL --max-time 1200 --retry 5 --retry-delay 2 \
        -r "${START}-${END}" -o "$TMP/part.$(printf '%02d' $i)" "$URL" \
        && [ "$(stat -c%s "$TMP/part.$(printf '%02d' $i)")" -eq $(( END - START + 1 )) ] && break
      echo "retry part $i (attempt $attempt)"
      sleep 2
    done
  ) &
done
wait

cat "$TMP"/part.* > "$OUT.part" && mv "$OUT.part" "$OUT"
GOT=$(stat -c%s "$OUT")
echo "下载完成: $GOT bytes"
echo "sha256: $(sha256sum "$OUT" | cut -d' ' -f1)"
rm -rf "$TMP"
