"""Log Pi 5 power while any command runs, for the energy of workloads timed elsewhere.

Reads the PMIC (`vcgencmd pmic_read_adc`, SoC and memory rails) 10 times a second in a
separate process, measures idle power first, runs the command, and writes:
    <out>.csv    t_s, watts, temp_c for every reading (t_s from the start of the idle wait)
    <out>.json   idle power, mean power while the command ran, duration, energy, exit code

Used by pi/lm/energy_run.sh for the LM detectors, e.g.
    python scripts/power_log.py --out pi/overhead/results/pi-20261201/lm/0.6b-probe-power -- \\
        ~/lm-venv/bin/python pi/lm/pi_bench.py ...

The command's output and exit code pass through. Same method as scripts/09_overhead.py, so
the numbers are comparable.
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from sdc.overhead.measure import PowerSampler, read_cpu_temp_c, read_pmic_power, read_throttled


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="output path without extension")
    parser.add_argument("--idle-seconds", type=float, default=30.0)
    parser.add_argument("--interval", type=float, default=0.1, help="seconds between readings")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- then the command to run")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("give a command after --")
    if read_pmic_power() is None:
        raise SystemExit("can't read power (vcgencmd pmic_read_adc gave nothing): run on a Pi 5")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Not out.with_suffix(): a name like "0.6b-probe-power" would lose ".6b-probe-power".
    csv_path, json_path = out.parent / f"{out.name}.csv", out.parent / f"{out.name}.json"

    info = {"command": command, "started": datetime.now(timezone.utc).isoformat(),
            "throttled_before": read_throttled(), "temp_before_c": read_cpu_temp_c(),
            "power_source": "vcgencmd pmic_read_adc (sum of V x A over PMIC rails)",
            "interval_s": args.interval}
    with PowerSampler(args.interval) as sampler:
        idle_start = time.monotonic()
        time.sleep(args.idle_seconds)
        run_start = time.monotonic()
        code = subprocess.call(command)
        run_end = time.monotonic()
        idle = sampler.mean_watts(idle_start, run_start)
        busy = sampler.mean_watts(run_start, run_end)
    seconds = run_end - run_start
    info.update({
        "exit_code": code, "finished": datetime.now(timezone.utc).isoformat(),
        "throttled_after": read_throttled(), "temp_after_c": read_cpu_temp_c(),
        "idle_w": idle, "mean_w": busy, "seconds": seconds,
        "energy_j": None if busy is None else busy * seconds,
        "active_energy_j": None if busy is None or idle is None else (busy - idle) * seconds,
        "samples": len(sampler.samples),
    })
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t_s", "watts", "temp_c"])
        for t, w, c in sampler.samples:
            writer.writerow([round(t - idle_start, 3), round(w, 4), c])
    json_path.write_text(json.dumps(info, indent=2))
    print(f"power: idle {idle:.2f} W, running {busy:.2f} W for {seconds:.1f} s = "
          f"{info['energy_j']:.1f} J ({info['active_energy_j']:.1f} J above idle); "
          f"wrote {json_path}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
