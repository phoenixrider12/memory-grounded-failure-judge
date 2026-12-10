#!/usr/bin/env bash
# Step 0: download the data into $DATA_ROOT (default: datasets/). Safe to re-run: resumes / skips finished files.
#
# Every table can be reproduced from the feature bank alone (no videos, no GPU):
#   bash scripts/00_download.sh features      # feature bank of ViFailback, AgiBot World and BotFails -> $FEATURE_ROOT
#                                             # (default: features/). RoboVAD (CC BY-NC-ND) may not be redistributed:
#                                             # recompute its features with step 1 (README, "Data")
# The raw datasets are needed only to extract features again, to build VLM judge cases and for Fig. 1:
#   bash scripts/00_download.sh vifailback    # ~28 GB
#   bash scripts/00_download.sh botfails      # ~9 GB, Apache-2.0
#   bash scripts/00_download.sh robovad       # ~7 GB, CC BY-NC-ND 4.0: download it yourself, never redistribute
#                                             # the data or anything derived from it (features, images)
#   bash scripts/00_download.sh agibot [all | CHUNK ...]
#       AgiBot World 2026 Theme 3 (CC BY-NC-SA 4.0) tar chunks (each 4-65 GB), given as repo paths without ".tar.gz";
#       "all" = the 15 chunks behind the results (~300 GB of tars); default: two small chunks (~12 GB). Each is
#       extracted to $DATA_ROOT/agibot/<task>__<type>__<range>/, skipping depth and fisheye videos.
# Needs the Hugging Face CLI (`hf`, from huggingface_hub; `hf auth login` for gated or private repos), curl, unzip.
set -euo pipefail
cd "$(dirname "$0")/.."
D=${DATA_ROOT:-datasets}
F=${FEATURE_ROOT:-features}

AGIBOT_DEFAULT=(
  ReinforcementLearning/Home/task_12192/HG-DAgger/20857245_20857259   # coins into piggy bank, human corrections
  ReinforcementLearning/Home/task_12228/Rollout/20838754_20838881     # plates/bowls into dish rack, policy rollouts
)
AGIBOT_ALL=(  # 5 policy-rollout tasks (12192 12228 6687 6688 7093) + 5 industry tasks held out (6671 6673 6674 6767 6809)
  "${AGIBOT_DEFAULT[@]}"
  ReinforcementLearning/Home/task_12192/Rollout/16723286_16831201
  ReinforcementLearning/Home/task_12192/Rollout/16831204_16831410
  ReinforcementLearning/Home/task_12228/Rollout/20832509_20838737
  ReinforcementLearning/Industry/task_6687/PolicyRollout/20709332_20845245
  ReinforcementLearning/Industry/task_6687/PolicyRollout/20845808_20895544
  ReinforcementLearning/Industry/task_6688/PolicyRollout/20685308_20827777
  ReinforcementLearning/Industry/task_6688/PolicyRollout/20827779_20831575
  ReinforcementLearning/Industry/task_7093/PolicyRollout/20869751_20891093
  ReinforcementLearning/Industry/task_6671/1265487_2874125
  ReinforcementLearning/Industry/task_6673/1818092_2783972
  ReinforcementLearning/Industry/task_6674/1271704_2877225
  ReinforcementLearning/Industry/task_6767/2765804_2881838
  ReinforcementLearning/Industry/task_6809/1694349_2928543
)

robovad() {  # Zenodo throttles single connections (~200 KB/s): fetch 48 byte ranges, 16 at a time, then unzip
  local url="https://zenodo.org/records/22754659/files/RoboVAD.zip?download=1" out=$D/robovad
  [ -f "$out/RoboVAD/annotations.json" ] && { echo "have $out"; return; }
  mkdir -p "$out/parts"
  local size n=48 chunk
  size=$(curl -sSLI "$url" | grep -i "^content-length" | tail -1 | tr -dc 0-9)
  chunk=$(( (size + n - 1) / n ))
  seq 0 $((n - 1)) | xargs -P 16 -I{} bash -c '
    s=$(( {} * '"$chunk"' )); e=$(( s + '"$chunk"' - 1 )); [ $e -ge '"$size"' ] && e=$(( '"$size"' - 1 ))
    f='"$out"'/parts/p$(printf %03d {}); want=$(( e - s + 1 ))
    for try in 1 2 3 4 5 6 7 8; do
      have=$(stat -c%s "$f" 2>/dev/null || echo 0); [ "$have" -ge "$want" ] && break
      curl -sSL --max-time 3600 -r $(( s + have ))-$e "'"$url"'" >> "$f" || sleep 5
    done'
  for i in $(seq 0 $((n - 1))); do cat "$out/parts/p$(printf %03d "$i")"; done > "$out/RoboVAD.zip"
  [ "$(stat -c%s "$out/RoboVAD.zip")" -eq "$size" ] || { echo "RoboVAD.zip incomplete" >&2; exit 1; }
  (cd "$out" && unzip -q RoboVAD.zip && rm -rf RoboVAD.zip parts __MACOSX)
}

case "${1:-}" in
  features)   hf download cs224v-datasets/memjudge-features --repo-type dataset --local-dir "$F" --max-workers 8 ;;
  vifailback) hf download sii-rhos-ai/vifailback-dataset-lerobot --repo-type dataset --local-dir "$D/vifailback" --max-workers 16 ;;
  botfails)   hf download kantine/BotFails --repo-type dataset --local-dir "$D/botfails" --max-workers 8 ;;
  robovad)    robovad ;;
  agibot)
    shift
    if [ "${1:-}" = all ]; then chunks=("${AGIBOT_ALL[@]}"); else chunks=("${@:-${AGIBOT_DEFAULT[@]}}"); fi
    for c in "${chunks[@]}"; do
      IFS=/ read -r _ _ task type range <<< "$c"
      [ -z "$range" ] && { range=$type; type=Unspecified; }  # some Industry chunks sit directly under the task
      out="$D/agibot/${task}__${type}__${range}"
      [ -f "$out/meta/info.json" ] && { echo "have $out"; continue; }
      hf download agibot-world/AgiBotWorld2026 "$c.tar.gz" --repo-type dataset --local-dir "$D/agibot/_tar"
      skip=(--exclude='*head_depth*' --exclude='*fisheye*')
      part="$D/agibot/_partial_${task}__${type}__${range}"  # renamed when complete, so readers never see half a chunk
      rm -rf "$part" && mkdir -p "$part"
      tar -xzf "$D/agibot/_tar/$c.tar.gz" -C "$part" --strip-components=1 "${skip[@]}"  # tars wrap everything in data/
      mv "$part" "$out"
      rm "$D/agibot/_tar/$c.tar.gz"  # extracted copy is all we need
    done ;;
  *) echo "usage: $0 {features|vifailback|botfails|robovad|agibot [all|CHUNK ...]}" >&2; exit 1 ;;
esac
