#!/bin/bash
# Download a ModelScope model repo via direct parallel curl. HF is throttled to ~1KB/s on
# these boxes; ModelScope's weight CDN runs ~2MB/s/stream, so 6 parallel streams ~= 13MB/s.
# usage: ms_download.sh <modelscope_repo> <dest_dir> <n_shards>
REPO="$1"; DEST="$2"; NSHARD="$3"
BASE="https://modelscope.cn/models/$REPO/resolve/master"
mkdir -p "$DEST" || exit 1
cd "$DEST" || exit 1

FILES="config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt special_tokens_map.json"
if [ "$NSHARD" -gt 1 ]; then
  FILES="$FILES model.safetensors.index.json"
  for i in $(seq 1 "$NSHARD"); do
    FILES="$FILES model-$(printf '%05d' "$i")-of-$(printf '%05d' "$NSHARD").safetensors"
  done
else
  FILES="$FILES model.safetensors"
fi

echo "[$(date +%H:%M)] downloading $REPO ($NSHARD shards) -> $DEST"
printf '%s\n' $FILES | xargs -P 6 -I{} bash -c '
  f="{}"
  if [ -s "$f" ]; then echo "have $f"; else
    curl -sL -C - --retry 20 --retry-delay 3 -o "$f.part" "'"$BASE"'/$f" && mv "$f.part" "$f" && echo "got $f ($(du -h "$f" 2>/dev/null | cut -f1))"
  fi'

# verify all shards present
missing=0
for f in $FILES; do [ -s "$f" ] || { echo "MISSING $f"; missing=$((missing+1)); }; done
if [ "$missing" -eq 0 ]; then echo "[$(date +%H:%M)] DONE $REPO ($(du -sh . | cut -f1))"; else echo "[$(date +%H:%M)] INCOMPLETE: $missing files missing"; fi
