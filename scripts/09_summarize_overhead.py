"""Combine the Pi overhead run with the LM detectors' Pi timings and detection quality.

Action item: Part I.3c / Part III (cost vs. quality, E2)

Reads, all measured on the same fanless (throttled) Raspberry Pi 5:
    pi/overhead/results/pi-*/overhead.json    scripts/09_overhead.py (classical detectors;
                                              the newest folder, or --pi-json)
    pi/lm/results/pi-20261118/*/results.csv   LM probe pass, 400 runs per prompt per split
    pi/lm/results/pi-20261117/pi-0.6b/        LM single-pass and generative (a few runs each)
    pi/lm/results/pi-20261117/pi-1.7b/        the same for Qwen3-1.7B
    pi/lm/results/pi-overnight/               pi/lm/overnight_run.sh: 0.6B generative (500 runs)
                                              and 1.7B probe pass (800 runs per access level),
                                              all under one power log (overnight-power.*)
and detection quality from <paths.results>/evaluation/lm_comparison.csv.

Cost of a detector = the time it adds per run on top of the classifier (73 ms here). A
white-box detector also pays for the observation (min/max/mean/std at 6 points, computed
in the model); a black-box one only reads the logits.

Energy (if the Pi run measured power): energy added per run above idle, in mJ, from the PMIC
(SoC and memory rails). For the classical detectors it is measured; for white-box ones the
observation's share is its extra time x the classifier's active power (see build_table). For the LM, energy per query is
the LM's power above idle x its time: the power is measured if pi/lm/energy_run.sh results
are in pi/overhead/results/pi-*/lm/ (<model>-<pass>-power.json from scripts/power_log.py), and
otherwise taken from the classifier phase (full 4-thread load) as an estimate;
`energy_source` says which. Where the overnight run measured a detector (0.6B generative, 1.7B
probe), its power comes from the overnight power log, split by part with the part start and end
times in its log (lm-overnight.log). Writes <paths.results>/overhead/overhead.csv,
<paths.results>/overhead/lm_overnight_power.csv and the figure <paths.results>/figures/overhead.
"""

import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from sdc.config import REPO_ROOT, load_config
from sdc.eval import figures

LM_RESULTS = REPO_ROOT / "pi" / "lm" / "results"
OVERNIGHT = LM_RESULTS / "pi-overnight"
# "== <part> finished with exit code 0 Tue  1 Dec 04:25:31 EST 2026" (and the start line without
# "finished ..."), from pi/lm/overnight_run.sh.
_PART_LINE = re.compile(r"^== (\S+) (?:finished with exit code (\d+) )?"
                        r"\w{3} +(\d+ \w{3} [\d:]+) (\w+) (\d{4})$", re.M)
_ZONES = {"EST": -5, "EDT": -4, "UTC": 0}


def pi_phases(path: Path) -> tuple[dict, dict]:
    run = json.loads(path.read_text())
    timed = {p["phase"]: p["timing"]["p50_s"] * 1000 for p in run["phases"] if "timing" in p}
    return run, timed


def latest_pi_json() -> Path:
    found = sorted((REPO_ROOT / "pi" / "overhead" / "results").glob("pi-*/overhead.json"))
    if found:
        return found[-1]
    return REPO_ROOT / "runs" / "overhead" / "pi" / "overhead.json"     # the first, timing-only run


def energy_inputs(run: dict) -> dict | None:
    """Active energy per call (mJ) per phase, plus idle and full-load power; None without power."""
    if run.get("idle_w") is None:
        return None
    phases = {p["phase"]: p for p in run["phases"] if "timing" in p}
    active = {name: (p["power_w"] - run["idle_w"]) * p["timing"]["mean_s"] * 1000
              for name, p in phases.items() if p.get("power_w") is not None}
    return {"active_mj": active, "idle_w": run["idle_w"],
            "full_load_w": phases["classifier"].get("power_w")}


def overnight_parts(root: Path = OVERNIGHT) -> pd.DataFrame:
    """One row per finished part of the overnight run: model, pass, level, condition, queries,
    median seconds per query, and its power and energy from the overnight power log."""
    log = root / "lm-overnight.log"
    if not (log.exists() and (root / "overnight-power.json").exists()):
        return pd.DataFrame()
    info = json.loads((root / "overnight-power.json").read_text())
    started = datetime.fromisoformat(info["started"])
    power = pd.read_csv(root / "overnight-power.csv")
    begin, end = {}, {}
    for name, code, stamp, zone, year in _PART_LINE.findall(log.read_text()):
        if zone not in _ZONES:
            raise ValueError(f"{log}: unknown time zone {zone}")
        t = datetime.strptime(f"{stamp} {year}", "%d %b %H:%M:%S %Y").replace(
            tzinfo=timezone(timedelta(hours=_ZONES[zone])))
        seconds = (t - started).total_seconds()     # power.csv t_s counts from `started`
        if code == "":
            begin[name] = seconds
        elif code == "0":
            end[name] = seconds
    rows = []
    for name in begin:
        if name not in end or not (root / name / "results.csv").exists():
            continue
        res = pd.read_csv(root / name / "results.csv")
        window = power[(power["t_s"] >= begin[name]) & (power["t_s"] <= end[name])]
        model, pass_ = name.split("-")[:2]
        mean_w = window["watts"].mean()
        rows.append({
            "part": name, "model": model, "pass": pass_,
            "access_level": res["access_level"].iloc[0], "condition": res["condition"].iloc[0],
            "queries": len(res), "median_s": res["seconds"].median(),
            "seconds": end[name] - begin[name], "samples": len(window),
            "mean_w": mean_w, "idle_w": info["idle_w"], "active_w": mean_w - info["idle_w"],
            "mean_temp_c": window["temp_c"].mean(),
            "active_j_per_query": (mean_w - info["idle_w"]) * (end[name] - begin[name]) / len(res),
        })
    return pd.DataFrame(rows)


def lm_medians(overnight: pd.DataFrame | None = None) -> pd.DataFrame:
    """Median seconds per (model, pass, access level, condition) from the Pi runs: the overnight
    run where it measured a detector (hundreds of runs), else Micah's runs."""
    rows = []
    if overnight is not None and len(overnight):
        for (model, pass_, level, cond), g in overnight.groupby(
                ["model", "pass", "access_level", "condition"]):
            rows.append({"model": model, "pass": pass_, "access_level": level, "condition": cond,
                         "median_s": (g["median_s"] * g["queries"]).sum() / g["queries"].sum(),
                         "n": int(g["queries"].sum())})
    have = {(r["model"], r["pass"], r["access_level"], r["condition"]) for r in rows}
    long_run = pd.concat([pd.read_csv(LM_RESULTS / "pi-20261118" / f"pi-0.6b-{s}" / "results.csv")
                          for s in ("fit", "eval")])
    for (level, cond), g in long_run.groupby(["access_level", "condition"]):
        if ("0.6b", "probe", level, cond) not in have:
            rows.append({"model": "0.6b", "pass": "probe", "access_level": level, "condition": cond,
                         "median_s": g["seconds"].median(), "n": len(g)})
    for model in ("0.6b", "1.7b"):
        short = pd.read_csv(LM_RESULTS / "pi-20261117" / f"pi-{model}" / "results.csv")
        for (pass_, level, cond), g in short.groupby(["pass", "access_level", "condition"]):
            if (model == "0.6b" and pass_ == "probe") or (model, pass_, level, cond) in have:
                continue                     # a long run measured this on hundreds of runs
            rows.append({"model": model, "pass": pass_, "access_level": level, "condition": cond,
                         "median_s": g["seconds"].median(), "n": len(g)})
    return pd.DataFrame(rows)


def lm_peak_mb(model: str) -> float:
    summary = json.loads((LM_RESULTS / "pi-20261117" / f"pi-{model}" / "summary.json").read_text())
    return summary["rss_peak_mb"]


def build_table(run: dict, timed: dict, lm: pd.DataFrame, quality: pd.DataFrame,
                lm_power: dict | None = None) -> pd.DataFrame:
    observe = timed["classifier_monitored"] - timed["classifier"]     # white-box observation
    logits = timed["entropy (black-box features)"]                    # softmax features
    energy = energy_inputs(run)
    auc = quality.set_index("detector")
    classical_mb = run["peak_rss_mb"]
    # The white-box observation's energy: its extra time x the classifier's active power. Not
    # the difference of the two measured phases: they run one after the other while the
    # fanless Pi heats up, so the second runs throttled at lower power and the difference
    # mixes the observation's cost with the throttling (it can even come out negative).
    observe_mj = None
    if energy is not None and energy["full_load_w"] is not None:
        observe_mj = observe / 1000 * (energy["full_load_w"] - energy["idle_w"]) * 1000

    def classical_mj(phase: str, level: str) -> float | None:
        if energy is None:
            return None
        return (observe_mj if level == "whitebox" else 0.0) + energy["active_mj"][phase]

    phases = {"range_whitebox": "range check", "confidence_blackbox": "entropy (black-box features)"}
    rows = [
        ("Range check", "classical", "whitebox", observe + timed["range check"], "range_whitebox"),
        ("Entropy check", "classical", "blackbox", logits, "confidence_blackbox"),
        ("Logistic regression", "classical", "blackbox", timed["learned_blackbox"], "learned_blackbox_subset"),
        ("Logistic regression", "classical", "whitebox", observe + timed["learned_whitebox"], "learned_whitebox_subset"),
        ("Boosted trees", "classical", "blackbox", timed["boosted_blackbox"], "boosted_blackbox_subset"),
        ("Boosted trees", "classical", "whitebox", observe + timed["boosted_whitebox"], "boosted_whitebox_subset"),
    ]
    table = [{"detector": name, "family": family, "access_level": level, "model": "",
              "condition": "", "added_ms": ms, "peak_memory_mb": classical_mb, "n_timed": 5000,
              "auroc": auc.loc[key, "auroc_weighted"] if key in auc.index else None,
              "auroc_in_range": auc.loc[key, "auroc_in_range"] if key in auc.index else None,
              "added_mj": classical_mj(phases.get(key, key.replace("_subset", "")), level),
              "energy_source": (None if energy is None else "measured" if level == "blackbox"
                                else "measured + observation estimated from its time")}
             for name, family, level, ms, key in rows]
    names = {"probe": "LM probe", "single": "LM single-pass", "gen": "LM generative"}
    keys = {"probe": "lm_probe", "single": "lm_single_pass", "gen": "lm_generative"}
    for r in lm.to_dict("records"):
        # Detection quality: lm_comparison.csv names the 0.6B detectors without the model size.
        size = "" if r["model"] == "0.6b" else f"_{r['model']}"
        key = f"{keys[r['pass']]}{size}_{r['access_level']}_{r['condition']}"
        extra = observe if r["access_level"] == "whitebox" else logits
        lm_power = lm_power or {}
        measured = (lm_power.get((r["model"], r["pass"], r["access_level"], r["condition"]))
                    or lm_power.get((r["model"], r["pass"])))
        if measured:
            added_mj = r["median_s"] * measured["active_w"] * 1000
            source = ("measured LM power (overnight) x LM time" if measured.get("overnight")
                      else "measured LM power x LM time")
        elif energy and energy["full_load_w"] is not None:
            added_mj = r["median_s"] * (energy["full_load_w"] - energy["idle_w"]) * 1000
            source = "estimated (time x full-load power)"
        else:
            added_mj, source = None, None
        table.append({
            "detector": names[r["pass"]], "family": "lm", "access_level": r["access_level"],
            "model": f"Qwen3-{r['model'].upper()}", "condition": r["condition"],
            "added_ms": r["median_s"] * 1000 + extra, "peak_memory_mb": lm_peak_mb(r["model"]),
            "n_timed": r["n"],
            "auroc": auc.loc[key, "auroc_weighted"] if key in auc.index else None,
            "auroc_in_range": auc.loc[key, "auroc_in_range"] if key in auc.index else None,
            "added_mj": added_mj, "energy_source": source,
        })
    out = pd.DataFrame(table)
    out["x_classifier"] = out["added_ms"] / timed["classifier"]
    return out


def lm_power(results_root: Path) -> dict:
    """Measured LM power above idle (W) per (model, pass), from pi/lm/energy_run.sh results:
    <results_root>/pi-<date>/lm/<model>-<pass>-power.json; the newest run of each wins."""
    found = {}
    for path in sorted(results_root.glob("pi-*/lm/*-power.json")):
        data = json.loads(path.read_text())
        model, _, pass_ = path.name.removesuffix("-power.json").partition("-")
        if data.get("exit_code") == 0 and data.get("mean_w") is not None and data.get("idle_w") is not None:
            found[(model, pass_)] = {"active_w": data["mean_w"] - data["idle_w"], "mean_w": data["mean_w"],
                                     "idle_w": data["idle_w"], "seconds": data["seconds"]}
    return found


def add_overnight_power(found: dict, overnight: pd.DataFrame) -> dict:
    """Overnight power per (model, pass, level, condition), weighted by each part's duration;
    it is measured over hours, so it takes precedence over the short energy run."""
    found = dict(found)
    if len(overnight):
        for key, g in overnight.groupby(["model", "pass", "access_level", "condition"]):
            mean_w = (g["mean_w"] * g["seconds"]).sum() / g["seconds"].sum()
            found[key] = {"active_w": mean_w - g["idle_w"].iloc[0], "mean_w": mean_w,
                          "idle_w": g["idle_w"].iloc[0], "seconds": g["seconds"].sum(),
                          "overnight": True}
    return found


def main(config_path: str | None, pi_json: str | None) -> None:
    results = Path(load_config(config_path)["paths"]["results"])
    pi_json = Path(pi_json) if pi_json else latest_pi_json()
    print(f"Pi run: {pi_json.relative_to(REPO_ROOT)}")
    run, timed = pi_phases(pi_json)
    quality = pd.read_csv(results / "evaluation" / "lm_comparison.csv")
    overnight = overnight_parts()
    measured_lm = add_overnight_power(lm_power(REPO_ROOT / "pi" / "overhead" / "results"), overnight)
    for key, m in sorted(measured_lm.items()):
        print(f"LM {' '.join(key)}: {m['mean_w']:.2f} W running, {m['idle_w']:.2f} W idle "
              f"({m['seconds']:.0f} s measured{', overnight' if m.get('overnight') else ''})")
    table = build_table(run, timed, lm_medians(overnight), quality, measured_lm)
    out = results / "overhead"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "overhead.csv", index=False)
    if len(overnight):
        overnight.to_csv(out / "lm_overnight_power.csv", index=False)
        print("\novernight run, by part (power from the PMIC log, idle measured before it):")
        print(overnight[["part", "queries", "median_s", "seconds", "mean_w", "active_w",
                         "mean_temp_c", "active_j_per_query"]].to_string(
                             index=False, float_format=lambda v: f"{v:.2f}"))
        print()
    figures.plot_overhead(table, timed["classifier"], results / "figures" / "overhead")

    pd.set_option("display.width", 200)
    temps = [t for t in [run["temp_before_c"], run["temp_after_c"]] + [p["temp_c"] for p in run["phases"]]
             if t is not None]
    print(f"{run['device']}, fanless: {min(temps):.0f}-{max(temps):.0f} C, "
          f"{run['throttled_before']} -> {run['throttled_after']}")
    print(f"classifier alone {timed['classifier']:.1f} ms; white-box observation "
          f"+{timed['classifier_monitored'] - timed['classifier']:.1f} ms\n")
    if run.get("idle_w") is not None:
        e = energy_inputs(run)
        print(f"power (PMIC rails): idle {run['idle_w']:.2f} W, classifier running "
              f"{e['full_load_w']:.2f} W, classifier {e['active_mj']['classifier']:.1f} mJ per image above idle\n")
    print(table[["detector", "access_level", "model", "condition", "added_ms", "x_classifier",
                 "added_mj", "energy_source", "peak_memory_mb", "n_timed", "auroc", "auroc_in_range"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {out / 'overhead.csv'} and {results / 'figures' / 'overhead.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None, help="YAML overlay on configs/default.yaml")
    parser.add_argument("--pi-json", default=None,
                        help="default: the newest pi/overhead/results/pi-*/overhead.json")
    args = parser.parse_args()
    main(args.config, args.pi_json)
