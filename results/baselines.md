# Baseline results: CIC-UNSW-NB15 (deduplicated)

*Jobs 42069 (random split) and 42070 (time split), 15 October 2026. Raw rows are in `baselines_random.jsonl` and `baselines_time.jsonl`; the splits are described in `prep_report.json`.*

## Setup

- **Data:** `CICFlowMeter_out.csv`, 67 features after dropping 9 constant columns. Removed 15,897 rows whose identical feature vectors had conflicting labels, then exact duplicates. Benign fell from 3.44M to 1.82M rows.
- **Random split:** all attacks plus 4x as many benign, stratified 70/10/20. The other 1.5M benign rows form a held-out pool for measuring low false positive rates.
- **Time split:** train and validation on 22 Jan and 17 Feb 2015, test on 18 Feb 2015. Validation keeps up to 100k benign rows; the rest form a 1.4M benign pool.
- **Thresholds** for "TPR at x% FPR" are chosen on validation, then applied to test. "Pool FPR" is the realised false positive rate on the held-out benign pool when the target is 0.1%.
- **Seeds:** XGBoost, random forest and MLP report the mean ± std over 5 seeds. Logistic regression and TF-IDF are deterministic, so one run each.
- **Shortcut ablation** removes FWD Init Win Bytes, Bwd Init Win Bytes and Fwd Seg Size Min.

## T1: attack vs benign

| Split | Model | AUROC | TPR @1% FPR | TPR @0.1% FPR | Pool FPR (target 0.1%) | ECE | Latency p50, 1 flow (ms) | Throughput, batch of 10k (flows/s) |
|---|---|---|---|---|---|---|---|---|
| random | **XGBoost** | **0.9940** | **0.758 ± 0.003** | **0.395 ± 0.008** | 0.0008 | 0.0015 | 3.4 | 2.09M |
| random | Random forest | 0.9932 | 0.710 ± 0.003 | 0.303 ± 0.020 | 0.0009 | 0.0054 | 41.6 | 69k |
| random | MLP | 0.9925 | 0.699 ± 0.009 | 0.338 ± 0.024 | 0.0009 | 0.0028 | 1.5 | 380k |
| random | TF-IDF + LR (text) | 0.9915 | 0.676 | 0.228 | n/a | 0.0060 | 0.7 | 11k |
| random | Logistic regression | 0.9892 | 0.542 | 0.149 | 0.0009 | 0.0084 | 1.5 | 1.02M |
| time | **XGBoost** | **0.9887** | **0.836 ± 0.004** | **0.419 ± 0.011** | **0.0014** | 0.0262 | 3.7 | 2.07M |
| time | Random forest | 0.9869 | 0.819 ± 0.003 | 0.271 ± 0.002 | 0.0010 | 0.0248 | 39.0 | 113k |
| time | MLP | 0.9856 | 0.769 ± 0.016 | 0.350 ± 0.012 | 0.0015 | 0.0282 | 1.3 | 526k |
| time | TF-IDF + LR (text) | 0.9832 | 0.768 | 0.199 | n/a | 0.0383 | 0.7 | 10k |
| time | Logistic regression | 0.9808 | 0.702 | 0.168 | 0.0016 | 0.0320 | 1.5 | 552k |

## T3: DoS vs everything else

| Split | Model | AUROC | AUPRC | TPR @1% FPR | TPR @0.1% FPR |
|---|---|---|---|---|---|
| random | XGBoost | **0.968** | 0.442 | 0.516 | 0.229 |
| random | Random forest | 0.947 | **0.474** | **0.553** | **0.261** |
| random | MLP | 0.955 | 0.323 | 0.376 | 0.152 |
| random | TF-IDF + LR | 0.950 | 0.190 | 0.293 | 0.067 |
| time | XGBoost | **0.957** | 0.374 | **0.698** | 0.370 |
| time | Random forest | 0.934 | **0.416** | 0.691 | **0.389** |

## T2: 10-class category

| Split | Model | Macro-F1 | Accuracy |
|---|---|---|---|
| random | Random forest | **0.575** | 0.921 |
| random | XGBoost | 0.570 | **0.925** |
| random | MLP | 0.486 | 0.919 |
| random | TF-IDF + LR | 0.375 | 0.909 |
| time | Random forest | **0.541** | 0.902 |
| time | XGBoost | 0.528 | **0.905** |

## Findings

1. **Deduplication matters.** XGBoost's TPR at 1% FPR falls from 0.880 with duplicates (exploration run) to 0.758 without. Results from the original `Data.csv` with a random split are inflated.
2. **Low false positive rates are the hard regime.** At 0.1% FPR the best model catches only 40% of attacks, against an AUROC of 0.994. Laya has to compete here, not on AUROC.
3. **Removing the shortcut features barely changes anything.** The largest change is XGBoost on the time split at 0.1% FPR, 0.419 to 0.408, and every metric moves by 0.02 or less. Their information is duplicated in other features. The other features may carry the same artefact, so "the model learned real attack behaviour" is not established.
4. **The time split is worse calibrated and its thresholds drift.** ECE rises about 17x for XGBoost (0.0015 to 0.026). At the 0.1% target, the realised pool FPR is 0.0013-0.0016 for XGBoost, the MLP and logistic regression. TPR is higher on the time split, probably because 18 Feb contains more attacks of the types the model learned well. Check the per-class composition before claiming this.
5. **DoS is the hardest decision.** The best DoS AUPRC is 0.47, against 0.97 for attack vs benign. DoS is likely confused with Exploits; check the T2 confusion matrix.
6. **Rare classes drag macro-F1 down** to about 0.57, while accuracy stays above 0.92 because benign dominates.
7. **Latency bar for Laya:** XGBoost takes 3.4 ms for a single flow (mostly Python overhead) and handles about 2M flows/s batched. The MLP takes 1.5 ms. Laya's self-reported ~40 ms per call is roughly 10-30x slower per decision.

## Targets for Laya

| Task | Number to beat (best baseline) |
|---|---|
| T1, random split | TPR 0.758 at 1% FPR; 0.395 at 0.1% FPR |
| T1, time split | TPR 0.836 at 1% FPR; 0.419 at 0.1% FPR; ECE 0.026 |
| T3, DoS | AUPRC 0.474; TPR 0.553 at 1% FPR |
| T2, category | Macro-F1 0.575 |
