#!/usr/bin/env bash
# Overnight LM detection-quality runs on the Pi, one after another, with a phone notification
# (scripts/notify.sh, ntfy) after each part:
#
#   Run 1  Qwen3-0.6B generative detector (reasons, then answers), white-box zero-shot:
#          400 eval runs, then 100 fit runs (their masked runs set the 5% false-alarm threshold).
#          Answers RQ4: does generated reasoning help?          ~6.5 h fanless (48 s per run)
#   Run 2  Qwen3-1.7B probe pass (single-pass score + hidden state for the probe):
#          black-box zero-shot on 400 eval + 400 fit runs       ~1.5 h
#          then white-box zero-shot on 400 eval + 400 fit runs  ~4.5 h
#          Answers: does a bigger LM help?
#
# The subset prompt files list SDC and masked runs alternately in a seeded random order, so a
# part stopped early still holds a balanced random sample. Every part saves every 20 queries
# and resumes where it stopped, so it is safe to stop (kill) and rerun this script.
#
# On the Pi, with VS Code closed (1.7B needs about 3 GB free), from Arvin's checkout:
#   cd ~/lm-sdc-detectors
#   NTFY_RETRY_MINUTES=720 nohup scripts/notify.sh bash pi/lm/overnight_run.sh > ~/lm-overnight.log 2>&1 &
#   tail -5 ~/lm-overnight.log
# Results: pi/lm/results/pi-overnight/<part>/ (results.csv, summary.json, hidden.npz, reasoning).
set -uo pipefail

REPO=${REPO:-$HOME/lm-sdc-detectors}
LMPY=${LMPY:-$HOME/lm-venv/bin/python}
KIT=${KIT:-$HOME/pi-kit}
MODELS=${MODELS:-$HOME/models}
OUT=${OUT:-pi/lm/results/pi-overnight}
cd "$REPO"

notify() {   # in the background, so an offline Pi (notify.sh retries) never holds up the runs
  scripts/notify.sh --message "$1" >/dev/null 2>&1 &
}

for f in "$LMPY" "$KIT/prompts-eval.jsonl" "$KIT/prompts-fit.jsonl" \
         "$MODELS/Qwen3-0.6B-Q4_K_M.gguf" "$MODELS/Qwen3-1.7B-Q4_K_M.gguf"; do
  [ -e "$f" ] || { echo "missing: $f"; notify "Overnight LM run could not start: missing $f"; exit 1; }
done
mkdir -p "$OUT"
echo "== start $(date)  out: $OUT"; free -m | head -2; vcgencmd measure_temp; vcgencmd get_throttled

# Prompt files with one access level / condition, for the probe pass (it runs every line).
only() {   # only <split> <level> <condition>  -> path of the filtered prompt file
  local path="$KIT/prompts-$1-$2-$3.jsonl"
  [ -f "$path" ] || python3 -c "
import json, sys
with open('$KIT/prompts-$1.jsonl') as f, open('$path', 'w') as out:
    for line in f:
        p = json.loads(line)
        if p['access_level'] == '$2' and p['condition'] == '$3':
            out.write(line)"
  echo "$path"
}

part() {   # part <name> <model> <pi_bench args...>; returns pi_bench's exit code
  local name=$1 model=$2; shift 2
  if [ -f "$OUT/$name/summary.json" ]; then echo "already done: $name"; return 0; fi
  echo "== $name $(date)"; vcgencmd measure_temp
  "$LMPY" pi/lm/pi_bench.py --repo "$REPO" --gguf "$MODELS/Qwen3-$model-Q4_K_M.gguf" \
      --out "$OUT/$name" "$@" 2>&1 | grep --line-buffered -v "embeddings required"
  local code=${PIPESTATUS[0]}
  echo "== $name finished with exit code $code $(date)"
  return "$code"
}

report() {   # report <name> <ok message>
  if [ "$2" -eq 0 ]; then
    local n; n=$(($(wc -l < "$OUT/$1/results.csv") - 1))
    notify "Overnight LM: $1 done ($n queries). $3"
  else
    notify "Overnight LM: $1 FAILED (exit $2), continuing with the next part. Check ~/lm-overnight.log"
  fi
}

# ---- Run 1: 0.6B generative, white-box zero-shot --------------------------------------------
GEN=(--passes none --gen-level whitebox --gen-condition zero_shot)
part 0.6b-gen-eval 0.6B --prompts "$KIT/prompts-eval.jsonl" --runs 400 --gen-runs 400 "${GEN[@]}"
report 0.6b-gen-eval $? "Next: 100 fit runs for the threshold."
part 0.6b-gen-fit 0.6B --prompts "$KIT/prompts-fit.jsonl" --runs 100 --gen-runs 100 "${GEN[@]}"
code=$?
report 0.6b-gen-fit $code "Run 1 (generative) complete. Starting run 2 (1.7B probe)."

# ---- Run 2: 1.7B probe -----------------------------------------------------------------------
avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
if [ "$avail" -lt 3000 ]; then
  echo "SKIPPED run 2: only $avail MB available, need about 3000 (close VS Code)"
  notify "Overnight LM: run 2 (1.7B) SKIPPED, only $avail MB memory free. Close VS Code and rerun."
else
  for cfg in "blackbox zero_shot" "whitebox zero_shot"; do
    set -- $cfg
    for split in eval fit; do
      name="1.7b-probe-$split-$1-$2"
      part "$name" 1.7B --prompts "$(only "$split" "$1" "$2")" --runs 400 --gen-runs 0 --passes probe
      report "$name" $? ""
    done
  done
fi

echo "== all done $(date)"; vcgencmd measure_temp; vcgencmd get_throttled
ls "$OUT"
