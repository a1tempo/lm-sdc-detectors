# lm-sdc-detectors
Comparing small language models against classical detectors for catching silent data corruption (bit-flip faults) in a ResNet-18 EuroSAT classifier on a Raspberry Pi 5.

Reem Shehayib, Micah Brody, Arvin Islam-Gomes (Notre Dame)

> **Status: experiments complete (December 1, 2026).** The fault campaign (110k runs), classical and LM detectors, evaluation, and the Pi overhead and energy runs are done. **Results, figures and caveats: [docs/results.md](docs/results.md).** Paper and poster are next.
>
> **Start with [docs/README.md](docs/README.md)** for full project context: what is built, how it fits together, decisions, known issues, and what is next.

## Setup
```bash
python3.12 -m venv .venv && source .venv/bin/activate   # Python 3.11 or newer
pip install -e ".[dev]"
pytest                                                  # no real data needed
```

The optional extras add TFLite and llama.cpp (`pip install -e ".[tflite,lm]"`). They aren't needed yet and haven't been tested here.

The EuroSAT images are in the repo at `data/EuroSAT_RGB/` (27,000 JPGs, about 88 MB), so everyone uses the same file list. Checkpoints, models, and run outputs are gitignored; put them at the paths in `configs/default.yaml`:
- `checkpoints/resnet18_eurosat.pt`: trained weights as a plain state_dict (on the shared Drive, `lm-sdc-share/`)
- `checkpoints/test_indices.json`: test-split indices (on the shared Drive); without it, the seed-42 split is reproduced
- `models/*.tflite`, `models/*.gguf`

## Layout
| Path | What | Planning item | Status |
|---|---|---|---|
| `src/sdc/data/eurosat.py` | transforms, held-out test split (seed 42), correct-image filter, fit/eval split | Part I.1 | Done |
| `src/sdc/model/` | ResNet-18, checkpoint loading, TFLite conversion, hooks on the 6 monitored points | | Done; FP32 TFLite conversion and inference used for the Pi runs (`10`, `11`) |
| `src/sdc/records/` | run-record schema (frozen at version 1, awaiting team review), Parquet shard I/O | Freeze run-record format | Done |
| `src/sdc/injection/` | FP32 bit flips, weight faults (in place), activation faults (PyTorchFI), labeling, resumable campaign | Part I.2 | Done |
| `src/sdc/observations/` | black-box / white-box stats, reference ranges, text serialization for prompts | Part I.3a | Done |
| `src/sdc/detectors/classical/` | sanity, confidence (entropy), range, quantile, learned (logreg), boosted trees | Part I.3b | Done (`06_score_classical.py`) |
| `src/sdc/detectors/lm/` | llama.cpp client, prompts, generative, single-pass, probe, optional API reference | Part II | Done (Micah); the API reference detector is a stub |
| `src/sdc/eval/` | AUROC, recall@5%FPR, bootstrap CIs over images, stratification, ablations, figures | Part I.3d, Part III | Done, except the ablation table |
| `src/sdc/overhead/` | latency, memory, thermal, PMIC power | Part I.3c, II.2c | Done (`measure.py`); `energy.py` and the analytical LM cost model are stubs |
| `scripts/` | pipeline entry points in run order | | All done except `00_export_models` and `04_pilot` (not needed: see docs/README.md) |
| `pi/` | Raspberry Pi 5 setup, overhead/energy and LM runs, with their results | Part II.1 | Done |
| `notebooks/reem_TFLite_EuroSAT_ResNet18.ipynb` | Reem's original training/conversion notebook (reference) | | Reference only |

## Pipeline
```
00_export_models   -> 01_make_splits -> 02_clean_runs -> 03_reference_ranges
-> 04_pilot -> 05_inject (fit, eval) -> 06_score_classical -> 07_score_lm
-> 08_evaluate, 08_figures -> 09_prepare_overhead (Mac) -> 09_overhead (Pi) -> 09_summarize_overhead
10_export_faulty_tflite (Mac) -> 11_run_faulty_tflite (Pi): faulty models on the Pi, checked against PyTorch
LM detectors on the Pi: pi/lm/ (pi_bench.py, energy_run.sh, overnight_run.sh)
```

`05_inject` can be stopped at any time. Run the same command again to resume.

## Owners (from the proposal)
- Reem & Arvin: fault injection, classical detectors, overhead measurement
- Micah: language-model detectors

## Credits
Model training and TFLite conversion code adapted from
[reemshehayib/TFLite-Deployment-of-ResNet18-on-EuroSAT-Dataset](https://github.com/reemshehayib/TFLite-Deployment-of-ResNet18-on-EuroSAT-Dataset).
