# Raspberry Pi 5 setup

Target: Pi 5, 4 GB, 4x Cortex-A76 @ 2.4 GHz, CPU only, no fan (no Hailo NPU: it cannot be
fault-injected or observed layer by layer). Debian 13 (trixie), Python 3.13. The classifier
and the LM detectors share the same 4 GB; Qwen3-1.7B needs about 3 GB free (close VS Code).

**Status: done (December 1, 2026).** Faulty LiteRT models, classical overhead and energy, and
the LM runs have all run here; results are in `pi/overhead/results/` and `pi/lm/results/`, and
summarized in [docs/results.md](../docs/results.md).

## Running the faulty LiteRT models (scripts/11_run_faulty_tflite.py)

The faulty models are made on a Mac by `scripts/10_export_faulty_tflite.py` (one FP32
`.tflite` per weight fault, about 43 MB each) and carried to the Pi on an SD card / USB
drive. The Pi runner needs only numpy, Pillow, PyYAML and ai-edge-litert, not PyTorch.

1. Get the code and a light Python environment (64-bit Raspberry Pi OS):
   ```bash
   git clone https://github.com/a1tempo/lm-sdc-detectors.git
   cd lm-sdc-detectors
   python3 -m venv .venv
   .venv/bin/pip install numpy pillow pyyaml ai-edge-litert
   .venv/bin/pip install --no-deps -e .
   ```
   The EuroSAT images come with the repo. If `ai-edge-litert` has no wheel for the Pi's
   Python version, use a Python version it supports and note it here.
2. Copy the clean model from the shared Drive folder: `lm-sdc-share/models/eurosat_fp32.tflite`
   to `models/eurosat_fp32.tflite`. The runner labels every faulty run against it.
3. Phone notifications (optional): `echo <your-topic> > .ntfy_topic` (see `scripts/notify.sh`).
4. Plug in the card and find it: `ls /media/$USER` (it is named `fLiteRT`). Then:
   ```bash
   source .venv/bin/activate
   python scripts/11_run_faulty_tflite.py --models-dir /media/$USER/fLiteRT/lm-sdc --count 3
   scripts/notify.sh python scripts/11_run_faulty_tflite.py --models-dir /media/$USER/fLiteRT/lm-sdc
   ```
   The first command is a quick check; the second runs the rest (it skips what is done
   and resumes after Ctrl-C).
5. Results go to `runs/pi_tflite/results.csv` (gitignored). Copy it back to the Mac / Drive.
   Each row has the PyTorch label next to the Pi label (`same_as_pytorch`).

## Overhead and energy of the classical detectors (scripts/09_overhead.py)

1. On the Mac, build the kit (LiteRT environment): `~/.venvs/lm-sdc-tflite/bin/python
   scripts/09_prepare_overhead.py` -> `runs/overhead_kit/` (about 92 MB).
2. Copy the repo and the kit to the Pi (on the Mac; keeps the Pi's own `.venv`):
   ```bash
   rsync -av --exclude '.venv' --exclude '__pycache__' --exclude '.pytest_cache' \
       --include 'runs/' --include 'runs/overhead_kit/***' --exclude 'runs/*' \
       ./ reem@reem-rpi.local:~/lm-sdc-detectors/
   ```
3. On the Pi, with internet once: `.venv/bin/pip install scikit-learn==<kit.json scikit_learn>`.
4. Check that power can be read: `vcgencmd pmic_read_adc` should list `..._A current(..)` and
   `..._V volt(..)` lines.
5. Run it (keeps going after SSH disconnects; about 10-15 min fanless):
   ```bash
   nohup scripts/notify.sh .venv/bin/python scripts/09_overhead.py > ~/overhead.log 2>&1 &
   ```
   Results go to `pi/overhead/results/pi-<date>/` (`overhead.json`, `power_trace.csv`).
   Copy that folder back to the same place on the Mac and commit it, so the team has it.

**Power** comes from the Pi 5's PMIC (`vcgencmd pmic_read_adc`): the sum of volts x amps over
its rails (SoC, memory, I/O), read 10 times a second in a separate process. It does not include
USB, Ethernet or regulator losses, so it is below wall power; it is for comparing workloads on
the same Pi. Idle power is measured for 30 s at the start and the end, and every phase reports
its mean power and energy per call (total and above idle). Fast phases run for at least 10 s.

**The LM's energy:** `pi/lm/energy_run.sh` runs short `pi_bench.py` benches (0.6B and 1.7B;
single-pass, probe and generative) each inside `scripts/power_log.py`, using Micah's LM setup on
the Pi (`~/lm-venv`, `~/models`, `~/pi-kit/prompts.jsonl`). About 25-35 min:
```bash
cd ~/lm-sdc-detectors && NTFY_RETRY_MINUTES=720 nohup scripts/notify.sh bash pi/lm/energy_run.sh > ~/lm-energy.log 2>&1 &
```
Results go to `pi/overhead/results/pi-<date>/lm/`; copy that folder back and commit it.
`scripts/09_summarize_overhead.py` then uses the LM's measured power x its timing (from the
long run) for energy per query, instead of the estimate from the classifier's power.

**Overnight LM quality run:** `pi/lm/overnight_run.sh` runs the 0.6B generative detector
(white-box zero-shot, 400 eval + 100 fit runs) and the 1.7B probe pass (black- and white-box
zero-shot, 400 + 400 each), notifying after each part; about 10 h. Run it inside
`scripts/power_log.py --interval 1 --out pi/lm/results/pi-overnight/overnight-power`, and copy
`~/lm-overnight.log` into `pi/lm/results/pi-overnight/` with the results:
`scripts/09_summarize_overhead.py` splits the power log by part using the times in that log.
Then `scripts/08_evaluate.py --only comparison ... --lm-overnight pi/lm/results/pi-overnight`.
The first run (Dec 1) ran at about 89 C, throttled the whole time.

The Pi has no fan and throttles at about 85 C; the LM timings were taken the same way, and
the script logs temperature and `vcgencmd get_throttled` before and after each phase.

## TODO
- [ ] OS and Python version (record here so everyone matches; the project needs 3.11 or newer)
- [ ] `pip install -e .[tflite,lm]` on the Pi; note any wheels that must be built from source
- [ ] Build llama.cpp / llama-cpp-python for ARM (OpenBLAS? NEON flags?)
- [ ] Download Qwen3 0.6B and 1.7B GGUF (4-bit) into `models/`
- [ ] Confirm yes/no next-token probabilities and final hidden states are readable
      (`sdc.detectors.lm.llama_client.QwenClient`)
- [ ] Confirm PyTorchFI runs on the Pi, or decide to inject on a workstation and
      only measure overhead on the Pi. It works on a Mac with torch 2.15
- [ ] Pin package versions so the Pi and other machines match
- [ ] If the campaign runs here, try stopping and resuming `scripts/05_inject.py`
- [ ] Power measurement: inline tester model, idle-power procedure (Shehayib & Kogge, 2026)
- [ ] Thermal: cooler/fan setup, log `/sys/class/thermal/thermal_zone0/temp`
