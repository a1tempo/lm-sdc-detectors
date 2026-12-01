# Results

Every number the paper and poster need, where it comes from, and what to be careful about.
Regenerate the tables and figures with `scripts/08_evaluate.py`, `scripts/08_figures.py` and
`scripts/09_summarize_overhead.py` (see [README.md](README.md)); the `results/` folder is also on
the shared Drive (`lm-sdc-share/results/`). Numbers below are as of December 1, 2026.

**Setup in one line:** ResNet-18 on EuroSAT (97.96% test accuracy), single FP32 bit flips in
weights or activations, SDC vs. masked, thresholds frozen at 5% false alarms on a separate fit
split, measured on a fanless Raspberry Pi 5 (4 GB, CPU only).

## Headline findings

1. **Classical detectors win.** White-box boosted trees reach AUROC 0.999 [0.999, 0.999] and
   catch 99.6% of SDCs at 2.3% false alarms, for 11 ms and 0.04 J per image on the Pi.
2. **Asking a small LM directly fails.** Single-pass Qwen3 is at or below chance (AUROC 0.06 to
   0.64, depending on prompt), and so is a bigger model (1.7B: 0.16 white-box, 0.52 black-box).
3. **Letting it reason does not help (RQ4).** The 0.6B generative detector (thinks, then answers)
   gets 0.651 [0.595, 0.705], the same as single-pass (0.635), at 6x the time (31 s per run);
   on the 31 hardest SDCs it is at chance (0.504).
4. **The LM's hidden state does know.** A logistic-regression probe on the last hidden state
   reaches 0.983 to 0.993 (0.6B) and 0.985 to 0.987 (1.7B), close to the classical detectors, but
   700x to 2,700x slower and 450x to 2,200x the energy than boosted trees at the same access
   level, and not better than them.
5. **The bigger LM helps slightly on the hardest SDCs.** On the 31 SDCs whose layer statistics
   stay inside the normal ranges, the 1.7B probe beats the 0.6B probe by +0.030 [+0.003, +0.063]
   (black-box; white-box +0.020 [-0.002, +0.043], not significant).
6. **Few training faults are enough.** Trained detectors reach their final AUROC with 1 to 2
   faults per image (76 to 161 SDCs).

## The fault campaign

`runs/faults/{fit,eval}`, `scripts/05_inject.py`. 10 faults per image per (site, bit group),
uniform over the 21 layers.

| | fit | eval |
|---|---|---|
| images (correctly classified) | 910 | 920 |
| runs | 54,600 | 55,200 |
| masked | 53,677 (98.3%) | 54,269 (98.3%) |
| SDC | 771 (1.41%) | 767 (1.39%) |
| crash (NaN/Inf output) | 152 (0.28%) | 164 (0.30%) |

- **Where SDCs come from (eval):** 723 of 767 from exponent bits (701 from bit 30, the top
  exponent bit), 44 from the sign bit (activations only). **Mantissa flips caused no SDCs**
  (0 of 18,400 runs).
- **Crashes:** all 164 eval crashes are non-finite outputs from bit-30 flips (133 activation,
  31 weight). A crash is visible without a detector, so the detection task is SDC vs. masked.
- **31 "in-range" SDCs** (eval) keep every monitored layer's min/max inside the reference
  ranges from clean runs: the cases a range check cannot see. They are reported separately.

**On the Pi (LiteRT):** 301 faulty weight models (150 SDC, 120 masked, 31 crash in PyTorch)
converted to FP32 LiteRT give the same label and predicted class on the Pi in 301/301 cases
(`scripts/10_export_faulty_tflite.py`, `11_run_faulty_tflite.py`). So the PyTorch campaign
stands for the deployed model.

## Classical detectors, full eval split

`results/evaluation/overall.csv`. 767 SDC vs. 54,269 masked; 95% intervals from 1,000 image
bootstraps; recall and false-alarm rate at the threshold frozen on the fit split.

| Detector | Access | AUROC [95% CI] | Recall | False alarms | AUROC, 31 in-range SDCs |
|---|---|---|---|---|---|
| Boosted trees | white-box | **0.999** [0.999, 0.999] | 99.6% | 2.3% | 0.993 |
| Logistic regression | white-box | 0.997 [0.996, 0.998] | 98.8% | 5.5% | 0.989 |
| Boosted trees | black-box | 0.992 [0.986, 0.997] | 99.3% | 7.2% | 0.981 |
| Quantile range check | white-box | 0.981 [0.975, 0.988] | 96.6% | 2.5% | 0.567 |
| Range check (Eq. 1) | white-box | 0.978 [0.971, 0.985] | 96.0% | 1.4% | 0.493 |
| Logistic regression | black-box | 0.948 [0.933, 0.963] | 3.9% | 1.3% | 0.531 |
| Entropy (confidence) | black-box | 0.079 [0.060, 0.099] | 7.6% | 5.5% | **0.992** |
| Sanity (NaN/Inf) | both | 0.500 | 0% | 0% | 0.500 |

- **The range check and the entropy check complement each other.** The range check misses the
  in-range SDCs (0.49), and the entropy check catches exactly those (0.99): an in-range SDC makes
  the classifier *less* confident, while most SDCs make it *more* confident (hence AUROC 0.08
  overall: an inverted signal). The trained detectors combine both.
- **Black-box logistic regression** ranks well (0.948) but its frozen threshold catches only 3.9%:
  a linear score of the two black-box features cannot separate SDCs at a low false-alarm rate
  (both very confident and very unconfident outputs are suspicious); boosted trees can (99.3%).
- **Sanity check** scores 0.5 by construction: every NaN/Inf output is a crash, and crashes are
  excluded.

**Breakdowns** (`results/evaluation/strata_*.csv`, `results/figures/strata.png`, `layers.png`):

| Detector | Activation faults | Weight faults | Sign-bit SDCs | Exponent SDCs | fc layer |
|---|---|---|---|---|---|
| Boosted trees, white-box | 0.999 | 0.999 | 1.000 | 0.998 | |
| Range check | 0.956 | 0.994 | **0.792** | 0.987 | **0.795** |
| Entropy | 0.163 | 0.019 | 0.989 | 0.026 | |

The range check's weak spots: sign flips (a value changes sign but not size, so stays in range)
and the final fc layer (86 SDCs, AUROC 0.795).

**Training data** (`results/evaluation/data_size.csv`, `results/figures/data_size.png`), eval AUROC:

| Faults per image | Training SDCs | Boosted white-box | Logistic white-box | Boosted black-box |
|---|---|---|---|---|
| 1 | 76 | 0.998 | 0.992 | 0.987 |
| 2 | 161 | 0.999 | 0.997 | 0.987 |
| 10 (all) | 771 | 0.999 | 0.997 | 0.992 |

## Classical vs. LM detectors

`results/evaluation/lm_comparison.csv`, figures `roc_classical_vs_lm.png` and
`auroc_classical_vs_lm.png`. Same 400 eval runs for every detector (Micah's subset: all 31
in-range SDCs, 169 other SDCs, 200 masked), AUROC reweighted to the full eval split's mix.
Trained detectors (classical and LM probe) are trained on the same 400-run fit subset;
thresholds from that subset's masked runs. LM: Qwen3, Q4_K_M, llama.cpp on the Pi.

| Detector | Model | Access, prompt | AUROC [95% CI] | In-range SDCs | Recall | False alarms |
|---|---|---|---|---|---|---|
| Boosted trees | | white-box | 0.999 [0.999, 1.000] | 0.990 | 100% | 7.5% |
| Boosted trees | | black-box | 0.994 [0.986, 0.999] | 0.978 | 99.2% | 6.5% |
| LM probe | 0.6B | white-box, zero-shot | 0.993 [0.988, 0.997] | 0.952 | 97.3% | 9.5% |
| LM probe | 0.6B | black-box, zero-shot | 0.991 [0.980, 0.998] | 0.945 | 97.9% | 10.0% |
| LM probe | 1.7B | white-box, zero-shot | 0.987 [0.971, 0.997] | 0.972 | 97.9% | 6.5% |
| LM probe | 1.7B | black-box, zero-shot | 0.985 [0.966, 0.999] | 0.975 | 98.2% | 10.0% |
| LM generative | 0.6B | white-box, zero-shot | 0.651 [0.595, 0.705] | 0.504 | 29.7% | 12.0% |
| LM single-pass | 0.6B | white-box, zero-shot | 0.635 [0.576, 0.687] | 0.204 | 22.1% | 6.5% |
| LM single-pass | 1.7B | black-box, zero-shot | 0.522 [0.455, 0.592] | 0.180 | 0% | 7.5% |
| LM single-pass | 1.7B | white-box, zero-shot | 0.157 [0.119, 0.200] | 0.668 | 0.3% | 5.0% |
| LM single-pass | 0.6B | black-box, zero-shot | 0.143 [0.093, 0.195] | 0.235 | 0% | 7.0% |

Reference-prompt variants (0.6B only) are in the CSV: the probe 0.983 to 0.992, single-pass
0.06 to 0.33. Giving the LM the normal ranges did not help either detector.

**Paired differences** (same runs, 1,000 image bootstraps, 95% interval):

| Comparison | In-range SDCs | All SDCs (reweighted) |
|---|---|---|
| Probe 1.7B - 0.6B, black-box | **+0.030** [+0.003, +0.063] | -0.005 [-0.017, +0.002] |
| Probe 1.7B - 0.6B, white-box | +0.020 [-0.002, +0.043] | -0.006 [-0.020, +0.003] |
| Probe 1.7B - boosted trees, black-box | -0.003 [-0.021, +0.016] | -0.008 [-0.028, +0.007] |
| Probe 1.7B - boosted trees, white-box | -0.018 [-0.040, +0.001] | **-0.013** [-0.027, -0.002] |

**Why the direct LM detectors fail:** the 1.7B single-pass answers "yes, corrupted" for almost
every run (median score 1.000 for SDC and masked alike), and the 0.6B generative answers "no"
for most (median 0.018 SDC, 0.007 masked; 3 of 400 answers unparseable, scored 0.5). The
information is in the hidden state (the probe), not in the answer.

## Cost on the Pi

`results/overhead/overhead.csv`, `results/figures/overhead.png`. Raspberry Pi 5, 4 threads,
no fan. Time is the median added per image on top of the classifier; energy is above idle,
from the PMIC (`vcgencmd pmic_read_adc`, SoC and memory rails).

| | Time per image | Energy per image (above idle) | Peak memory |
|---|---|---|---|
| Classifier alone (LiteRT FP32) | 50.3 ms | 192 mJ (6.55 W vs. 2.40 W idle) | 524 MB (process) |
| White-box observation (layer stats in the model) | +10.1 ms | +42 mJ (estimated) | |
| Entropy check | +0.02 ms | +0.04 mJ | |
| Boosted trees, black-box | +0.93 ms | +2.9 mJ | |
| Boosted trees, white-box | +10.9 ms | +44 mJ | |
| Range check | +10.1 ms | +42 mJ | |
| LM probe 0.6B, black-box / white-box (zero-shot) | +2.5 s / +8.0 s | +6.3 J / +20 J | 1.7 GB |
| LM probe 1.7B, black-box / white-box (zero-shot) | +5.7 s / +17.0 s | +14 J / +41 J | 2.9 GB |
| LM single-pass 0.6B, black-box / white-box | +1.6 s / +5.1 s | +5.8 J / +18 J | 1.7 GB |
| LM generative 0.6B, white-box | +30.7 s | +72 J | 1.7 GB |

- The cheapest good detector (boosted trees, black-box) adds **2% to the classifier's time**;
  the best LM detector adds **50x to 340x** the classifier's time.
- LM power while running: 4.9 to 6.1 W (idle 2.4 to 2.8 W). Overnight (10.2 h, all parts):
  4.91 W mean, 87.5 kJ above idle (`results/overhead/lm_overnight_power.csv`).
- Timings: LM probe and generative are medians over 500 to 800 Pi runs; single-pass, the 1.7B
  reference prompts and the 1.7B generative (276 s, 1 run) over 1 to 4 runs.

## Figure map

| Figure | Shows | Use for |
|---|---|---|
| `results/figures/roc_classical_vs_lm.png` | ROC on the LM subset, black-box and white-box panels | RQ1 vs. RQ2/3, poster centerpiece |
| `results/figures/auroc_classical_vs_lm.png` | AUROC with CIs and in-range AUROC for every detector, incl. generative and 1.7B | RQ2 to RQ4, model size |
| `results/figures/overhead.png` | AUROC vs. time per image (log), and the cost of every detector | Cost vs. quality (E2) |
| `results/figures/strata.png` | AUROC by fault site and bit group | Where detectors fail |
| `results/figures/layers.png` | AUROC per layer | Range check on fc |
| `results/figures/data_size.png` | AUROC vs. faults per image | How much fault data is needed |

## Caveats for the paper

- **Fault model:** single bit flips in FP32 weights (flipped in place) and activations
  (PyTorchFI), one per inference, layers sampled uniformly (not by size). Results do not cover
  INT8 models, multi-bit faults, or faults in memory outside the model.
- **Mantissa flips never caused an SDC**, so "bit group" results are about exponent and sign.
- **LM results are on a 400-run subset** that over-samples the in-range SDCs; AUROC is
  reweighted to the full split. The in-range numbers rest on 31 SDCs, so their intervals are wide.
- **Generative threshold:** from 50 masked runs (only 100 fit runs were run), so its false-alarm
  rate came out at 12%, not 5%. Its AUROC does not depend on the threshold.
- **False alarms over 5%:** thresholds are frozen on out-of-fold fit scores, and a model trained
  on all the fit data scores eval runs a little differently, so some detectors overshoot 5% (up
  to 10%). In the data-size experiment this breaks the threshold completely for two settings
  (boosted white-box at 2 faults per image, boosted black-box at 8: 100% false alarms); their
  AUROC is unaffected, so report AUROC there.
- **Not in the proposal:** the quantile range check and boosted trees were added as baselines.
- **Thermals:** the Pi has no fan and throttles at ~85 C. The overnight LM run averaged 89 C and
  was throttled throughout; timings depend on temperature (an earlier, hotter classifier run
  measured 73 ms instead of 50 ms).
- **Power** is the PMIC's SoC and memory rails, not wall power (no USB, Ethernet or regulator
  losses). The white-box observation's energy is estimated from its time (direct differences
  were confounded by throttling).
- **LM scores on the Pi vs. a laptop** differ slightly (same model file and prompts, different
  CPU arithmetic); all LM numbers here are from the Pi.
- **Not measured:** 1.7B with reference prompts and 1.7B generative quality; black-box
  generative. The conclusions do not depend on them.
