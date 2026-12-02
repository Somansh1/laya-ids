# Laya-IDS: fine-tuning a decision model for network intrusion detection

I fine-tuned **Laya**, an open decision model built on ModernBERT-large (about 421M parameters, Apache-2.0), to detect attacks in network flows and in raw HTTP requests. I compared it against tuned classical models (XGBoost, random forest, MLP, TF-IDF text models) on detection rate at very low false-alarm rates, calibration and latency. A decision model reads text plus a typed question and returns probabilities in one forward pass, without generating text.

**Short answer:** on numeric flow features, XGBoost wins on every task and is about 100 times faster per flow. Laya is level with an MLP. On raw HTTP text under a change of day, Laya's decision threshold transfers better than the text baselines', though its ranking advantage is not statistically secure.

## Results (all measured; source files given)

**CIC-UNSW-NB15 flows, attack vs benign, deduplicated, mean ± std over 5 seeds.** Source: `results/laya/seed_summary.txt`, `results/baselines_*.jsonl` (via `src/summarise.py`).

| Split | Model | AUROC | TPR @ 1% FPR | TPR @ 0.1% FPR | ECE |
|---|---|---|---|---|---|
| random | XGBoost | 0.994 | 0.758 ± 0.003 | 0.395 ± 0.008 | 0.0015 |
| random | Laya | 0.991 | 0.693 ± 0.023 | 0.356 ± 0.009 | 0.0044 |
| time (train earlier days, test 18 Feb) | XGBoost | 0.989 | 0.836 ± 0.004 | 0.419 ± 0.011 | 0.026 |
| time | Laya | 0.982 | 0.740 ± 0.021 | 0.342 ± 0.027 | 0.038 |

Thresholds are chosen on validation data, then applied to the test set. Oversampling rare classes raises Laya's 10-class macro-F1 from 0.39 to 0.56 (random split) against 0.58 for random forest, at some cost to low-FPR detection.

**Latency** (`results/laya/bench.json`, one H100, single flow): Laya about 14-16 ms; XGBoost 0.13-0.17 ms on CPU. Batched: about 200 flows/s for Laya (GPU) against 0.43M-5.3M flows/s for XGBoost.

**SR-BH 2020 raw HTTP requests, train on 17-18 Jul, test on 19 Jul** (`results/srbh/`, 5 Laya seeds, 3 XGBoost seeds):

| Labels | Laya AUROC | Char n-gram XGBoost AUROC | Laya TPR @ 0.1% FPR (realised FPR) | XGBoost TPR @ 0.1% FPR (realised FPR) |
|---|---|---|---|---|
| published | 0.875 ± 0.036 | 0.842 ± 0.004 | 0.695 (0.087) | 0.658 (0.207) |
| cleaned eval | 0.903 ± 0.032 | 0.882 ± 0.003 | 0.675 (0.025) | 0.618 (0.096) |

The AUROC gap is not statistically secure (Welch p about 0.1-0.2). 27.7% of SR-BH's "Normal" requests match attack or scanner signatures (`results/srbh/clean/flags_report.json`), so I also report results on cleaned labels. On a random split, both models are near saturated (Laya 0.978 ± 0.019, XGBoost 0.992 TPR at 0.1% FPR).

The full tables, per-class recall, input-length study and discussion are in [`docs/DETAILED_RESULTS.md`](docs/DETAILED_RESULTS.md).

## Method

- **Data prep** (`src/prep.py`, `src/srbh_prep.py`): drop constant columns and conflicting labels, remove exact duplicates (47% of benign flows in CIC-UNSW-NB15 are duplicates, which inflate random-split scores), build a random split and a time split with a held-out benign pool.
- **Baselines** (`src/baselines.py`, `src/srbh_baselines.py`): logistic regression, TF-IDF, XGBoost, random forest, MLP, 5 seeds.
- **Laya** (`src/laya_ft.py`): each flow or request becomes text, and a typed question ("which category does this flow belong to?") is attached. Fine-tune with Laya's own training loop, fit temperatures for calibration, then score. Metrics: TPR at fixed FPR, AUROC, ECE, latency.

## Reproduce

Needs a CUDA GPU for Laya and a PBS cluster is optional (`jobs/` has the scripts I used).

```bash
bash setup_env.sh                     # conda env, installs Laya from source, caches weights
# put CICFlowMeter_out.csv, Data.csv, Label.csv in data/ (registration required, see Data below)
python src/explore.py data
python src/prep.py data prep results/explore_report.json
python src/baselines.py prep random results/baselines_random.jsonl
python src/summarise.py results/baselines_*.jsonl
python src/laya_ft.py build prep random laya_data/random_cat --questions category
python src/laya_ft.py train laya_data/random_cat ckpt/rand_cat_s0 --epochs 3 --seed 0
python src/laya_ft.py eval  laya_data/random_cat ckpt/rand_cat_s0
python src/laya_summary.py results/laya/seeds/*.json   # seed summary
# SR-BH: python src/srbh_prep.py data/srbh/data_capec_multilabel.csv prep_srbh
```

A full random-split Laya run took 3.6 h on one H100. `setup_env.sh` installs the CUDA 12.6 torch wheel; change the index URL for your driver.

## Layout

- `src/`: pipeline code (prep, baselines, Laya fine-tune and eval, SR-BH cleaning)
- `jobs/`: PBS job scripts, `setup_env.sh`, `requirements.txt`
- `results/`: every result file quoted above
- `data/sample/`: 100-row samples and 3 serialised training rows, for reading the schema only
- `docs/`: detailed results, paper draft

## Data

- **CIC-UNSW-NB15** (Canadian Institute for Cybersecurity, from UNSW-NB15): full data is not included; download it from the publisher. The 100-row samples are for illustration, and the publisher's terms apply to them.
- **SR-BH 2020** ([doi:10.7910/DVN/OGOIXX](https://doi.org/10.7910/DVN/OGOIXX)): CC0. Only a small sample is included.
- **Laya** model and code: Apache-2.0 ([code](https://github.com/NandhaKishorM/laya), [weights](https://huggingface.co/convaiinnovations/laya)). No weights are stored here.

## Limitations

- Laya results are 3-5 seeds; some gaps are within seed spread.
- Threshold TPRs on SR-BH's 19 Jul test day are affected by label noise. The signature-based cleaning is imprecise, so flagged requests were removed, not relabelled.
- Rare classes (Worms, Analysis, Backdoor) have few flows, so per-class numbers are noisy.
- Laya's CIC-UNSW-NB15 numbers were scored on probabilities, not log-odds, and were not re-scored.
- Latency varied between runs because the GPUs were shared; use `results/laya/bench.json`, and note the top-40 row is flagged as unreliable.
- Single dataset family per modality; no cross-dataset test.

## Licence

Code: MIT, see [LICENSE](LICENSE). Datasets and Laya keep their own licences.
