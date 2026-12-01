"""The overnight LM run's power log is split by part using the part times in its log."""

import importlib.util
import json

import pandas as pd
import pytest

from sdc.config import REPO_ROOT

spec = importlib.util.spec_from_file_location("summarize", REPO_ROOT / "scripts" / "09_summarize_overhead.py")
summarize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summarize)


def test_overnight_parts_splits_power_by_part(tmp_path):
    # Power logging started at 05:00:00 UTC = 00:00:00 EST; part a runs 00:01:00-00:02:00 EST at
    # 5 W, part b 00:02:00-00:04:00 EST at 4 W; 3 W outside the parts.
    (tmp_path / "overnight-power.json").write_text(json.dumps(
        {"started": "2026-12-01T05:00:00+00:00", "idle_w": 2.0}))
    t = list(range(0, 300))
    watts = [5.0 if 60 <= s <= 120 else 4.0 if 120 < s <= 240 else 3.0 for s in t]
    pd.DataFrame({"t_s": t, "watts": watts, "temp_c": 80.0}).to_csv(tmp_path / "overnight-power.csv", index=False)
    (tmp_path / "lm-overnight.log").write_text(
        "== start Tue  1 Dec 00:00:30 EST 2026  out: x\n"
        "== 0.6b-gen-eval Tue  1 Dec 00:01:00 EST 2026\n"
        "  gen ...\n"
        "== 0.6b-gen-eval finished with exit code 0 Tue  1 Dec 00:02:00 EST 2026\n"
        "== 1.7b-probe-eval-blackbox-zero_shot Tue  1 Dec 00:02:01 EST 2026\n"
        "== 1.7b-probe-eval-blackbox-zero_shot finished with exit code 0 Tue  1 Dec 00:04:00 EST 2026\n"
        "== 1.7b-probe-fit-blackbox-zero_shot Tue  1 Dec 00:04:00 EST 2026\n"
        "== 1.7b-probe-fit-blackbox-zero_shot finished with exit code 1 Tue  1 Dec 00:04:30 EST 2026\n")
    for name, level, n in (("0.6b-gen-eval", "whitebox", 4), ("1.7b-probe-eval-blackbox-zero_shot", "blackbox", 2),
                           ("1.7b-probe-fit-blackbox-zero_shot", "blackbox", 1)):
        (tmp_path / name).mkdir()
        pd.DataFrame({"access_level": level, "condition": "zero_shot", "seconds": [10.0] * n}).to_csv(
            tmp_path / name / "results.csv", index=False)

    parts = summarize.overnight_parts(tmp_path).set_index("part")
    assert list(parts.index) == ["0.6b-gen-eval", "1.7b-probe-eval-blackbox-zero_shot"]   # failed part left out
    gen = parts.loc["0.6b-gen-eval"]
    assert (gen["model"], gen["pass"], gen["queries"], gen["seconds"]) == ("0.6b", "gen", 4, 60)
    assert gen["mean_w"] == pytest.approx(5.0)
    assert gen["active_j_per_query"] == pytest.approx(3.0 * 60 / 4)
    probe = parts.loc["1.7b-probe-eval-blackbox-zero_shot"]
    assert probe["mean_w"] == pytest.approx(4.0)
    assert probe["access_level"] == "blackbox"

    power = summarize.add_overnight_power({}, summarize.overnight_parts(tmp_path))
    assert power[("1.7b", "probe", "blackbox", "zero_shot")]["active_w"] == pytest.approx(2.0)


def test_overnight_parts_without_a_run(tmp_path):
    assert summarize.overnight_parts(tmp_path).empty
