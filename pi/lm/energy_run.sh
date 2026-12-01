#!/usr/bin/env bash
# Power of the LM detectors on the Pi: short pi_bench.py runs, each wrapped in
# scripts/power_log.py (PMIC power, 30 s idle baseline first). About 25-35 min fanless.
#
# Gives each model/pass's mean power above idle; scripts/09_summarize_overhead.py multiplies
# it by the LM timings (the long run's 800 queries for the 0.6B probe) for energy per query.
# Runs from Arvin's checkout (~/lm-sdc-detectors, main), with Micah's LM venv and models:
#   cd ~/lm-sdc-detectors
#   nohup scripts/notify.sh bash pi/lm/energy_run.sh > ~/lm-energy.log 2>&1 &
#   tail -5 ~/lm-energy.log
# Safe to rerun: steps with a finished power file are skipped.
set -uo pipefail

REPO=${REPO:-$HOME/lm-sdc-detectors}
LMPY=${LMPY:-$HOME/lm-venv/bin/python}
PROMPTS=${PROMPTS:-$HOME/pi-kit/prompts.jsonl}
MODELS=${MODELS:-$HOME/models}
OUT=${OUT:-pi/overhead/results/pi-$(date +%Y%m%d)/lm}
cd "$REPO"

for f in "$LMPY" "$PROMPTS" "$MODELS/Qwen3-0.6B-Q4_K_M.gguf" .venv/bin/python; do
  [ -e "$f" ] || { echo "missing: $f"; exit 1; }
done
vcgencmd pmic_read_adc > /dev/null || { echo "can't read power (vcgencmd pmic_read_adc)"; exit 1; }
mkdir -p "$OUT"
echo "== start $(date)  out: $OUT"; free -m | head -2; vcgencmd measure_temp; vcgencmd get_throttled

step() {   # step <name> <model> <pi_bench args...>
  local name=$1 model=$2; shift 2
  if [ -f "$OUT/$name-power.json" ]; then echo "already done: $name"; return; fi
  rm -rf "$OUT/$name"            # pi_bench resumes from a folder; start each step clean
  echo "== $name $(date)"
  .venv/bin/python scripts/power_log.py --idle-seconds 30 --out "$OUT/$name-power" -- \
      "$LMPY" pi/lm/pi_bench.py --repo "$REPO" --prompts "$PROMPTS" \
      --gguf "$MODELS/Qwen3-$model-Q4_K_M.gguf" --out "$OUT/$name" "$@" 2>&1 \
    | grep --line-buffered -v "embeddings required"
}

step 0.6b-single 0.6B --passes single --runs 8 --gen-runs 0
step 0.6b-probe  0.6B --passes probe  --runs 8 --gen-runs 0
step 0.6b-gen    0.6B --passes none   --runs 2 --gen-runs 2

avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
if [ ! -f "$MODELS/Qwen3-1.7B-Q4_K_M.gguf" ]; then
  echo "SKIPPED 1.7B: model file not found"
elif [ "$avail" -lt 3000 ]; then
  echo "SKIPPED 1.7B: only $avail MB of memory available, need about 3000"
else
  step 1.7b-single 1.7B --passes single --runs 4 --gen-runs 0
  step 1.7b-probe  1.7B --passes probe  --runs 4 --gen-runs 0
  step 1.7b-gen    1.7B --passes none   --runs 1 --gen-runs 1
fi
echo "== done $(date)"; vcgencmd measure_temp; vcgencmd get_throttled
ls "$OUT"
