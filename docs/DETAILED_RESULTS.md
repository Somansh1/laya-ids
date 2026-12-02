# Laya-IDS: a calibrated decision model for network intrusion detection

This project fine-tunes **Laya**, an open-source *decision model*, on network-flow data from **CIC-UNSW-NB15**. It compares Laya against classical intrusion-detection baselines on three things: detection quality at very low false-alarm rates, calibration, and latency.

A decision model reads text plus a typed question and returns calibrated probabilities over the answers in a single forward pass. It never generates text. The question this project asks: can that kind of model match tuned tree ensembles on flow-level attack detection, and what does it cost in speed?

> **Status (21 Oct 2026):** SR-BH 2020 (raw HTTP) added and its labels cleaned (Sections 5b and 5b.1). Laya's ranking across days is level with the best text baseline, but its decision threshold transfers markedly better. The paper draft is in `docs/paper-draft.pdf`.
>
> Earlier: dataset analysis, cleaning, splits, all classical baselines, Laya zero-shot and pilots, and 5-seed Laya fine-tunes (plain and oversampled, both splits) are done. The headline numbers are in Section 5.5. Every number below is a real measurement from this repo's code; nothing is projected.

---

## Contents

1. [Background: what a decision model is](#1-background-what-a-decision-model-is)
2. [Dataset](#2-dataset)
3. [Architecture](#3-architecture)
4. [Methodology](#4-methodology)
5. [Results so far](#5-results-so-far)
6. [Repository layout](#6-repository-layout)
7. [Reproducing the pipeline](#7-reproducing-the-pipeline)
8. [Roadmap](#8-roadmap)
9. [References](#9-references)

---

## 1. Background: what a decision model is

| | Classical classifier (XGBoost, MLP) | Generative LLM | Decision model (Laya, Jev) |
|---|---|---|---|
| Input | Fixed numeric feature vector | Free text | Free text (the "state") plus typed questions |
| Output | Class scores | Generated text, which must be parsed | Probabilities over each question's options |
| Calibration | Usually needs post-hoc fitting | Poor; often over-confident | Trained for it (RL against proper scoring rules), plus fitted temperatures |
| Speed | Microseconds to milliseconds | Seconds | Tens of milliseconds |
| New task | Retrain on a new feature schema | Change the prompt | Change the question; fine-tune for accuracy |

**Laya** (Apache-2.0) is built on a ModernBERT-large encoder, about 421M parameters for the English checkpoint. It supports three question types:

- `choice`: pick one of N labelled options, each with an optional definition.
- `noul`: the probability that a statement is true.
- `score`: an ordinal level.

Sources: repository [NandhaKishorM/laya](https://github.com/NandhaKishorM/laya), weights [convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya). The vendor reports about 33-40 ms per question on a T4 GPU.

**Why it matters for intrusion detection.** A security decision is useful only if it arrives fast enough to act on, and if its confidence can be trusted enough to block automatically. Attacks are rare, so the operating point that matters is a **very low false positive rate**. At 1% FPR, a service seeing a million benign flows a day raises 10,000 false alarms a day. We therefore report detection rate (TPR) at 1% and 0.1% FPR, and calibration, rather than accuracy.

---

## 2. Dataset

### 2.1 Source

**CIC-UNSW-NB15** (Canadian Institute for Cybersecurity, 2024): the original UNSW-NB15 packet captures (UNSW Canberra, 2015, IXIA PerfectStorm traffic generator) re-processed with **CICFlowMeter**.

| File | Rows | Columns | Contents |
|---|---|---|---|
| `CICFlowMeter_out.csv` | 3,540,241 | 84 | All extracted flows: 7 identifier columns (Flow ID, Src/Dst IP, Src/Dst Port, Protocol, Timestamp), 76 flow features, and the label |
| `Data.csv` | 447,915 | 76 | The publisher's 80/20 benign-to-attack subset; features only |
| `Label.csv` | 447,915 | 1 | Numeric labels for `Data.csv` |
| `Readme.txt` | | | Label mapping: 0 Benign, 1 Analysis, 2 Backdoor, 3 DoS, 4 Exploits, 5 Fuzzers, 6 Generic, 7 Reconnaissance, 8 Shellcode, 9 Worms |

The full dataset requires registration at [unb.ca/cic/datasets/cic-unsw-nb15.html](https://www.unb.ca/cic/datasets/cic-unsw-nb15.html). This repo ships only small samples.

### 2.2 Samples in this repo (`data/sample/`)

| File | What it is |
|---|---|
| `CICFlowMeter_out_head100.csv` | First 100 rows of the full file, all 84 columns. Labels in these rows: 73 Benign, 19 Exploits, 4 Reconnaissance, 3 DoS, 1 Generic |
| `Data_head100.csv` + `Label_head100.csv` | First 100 rows of the publisher's 80/20 subset and their labels |
| `Readme.txt` | The publisher's label mapping |
| `laya_train_sample.jsonl` | Three training rows exactly as Laya sees them (Section 3.3) |

The sample is for reading the schema and running the code end to end. It is too small for meaningful metrics.

### 2.3 What exploration found

Produced by `src/explore.py`; full output in `results/explore_report.json`.

| Finding | Detail | Consequence |
|---|---|---|
| **Constant columns** | 9 of 76 features never vary: Bwd PSH Flags, Fwd/Bwd URG Flags, URG/CWR/ECE Flag Count, Fwd Bytes/Bulk Avg, Fwd Packet/Bulk Avg, Fwd Bulk Rate Avg | Dropped. **67 features are used.** |
| **Heavy duplication** | 31.8% of `Data.csv` rows are exact duplicates. In the full file, 47% of benign flows are duplicates (3.44M down to 1.82M) | A random split leaks duplicates across train and test and inflates scores. We deduplicate before splitting |
| **Conflicting labels** | 15,897 rows share an identical feature vector with a row of a different class | Dropped |
| **No identifiers in `Data.csv`** | No IPs, ports or timestamps | We rebuild our own splits from the full file, which has timestamps |
| **Strong single features** | `FWD Init Win Bytes`, `Bwd Init Win Bytes` and `Fwd Seg Size Min` each reach AUROC 0.974 alone | Possible traffic-generator fingerprints. Every baseline is also run without them |
| **Three capture days** | 22 Jan, 17 Feb and 18 Feb 2015 | Enables a train-on-earlier, test-on-later split |
| **Small minority classes** | Worms 236, Analysis 385 and Backdoor 452 flows after cleaning | Per-class results for these are noisy |

### 2.4 Class counts after cleaning (full file)

| Class | Raw | After dedup and conflict removal |
|---|---|---|
| Benign | 3,450,658 | 1,823,246 |
| Exploits | 30,951 | 30,808 |
| Fuzzers | 29,613 | 25,737 |
| Reconnaissance | 16,735 | 11,975 |
| Generic | 4,632 | 4,325 |
| DoS | 4,467 | 4,299 |
| Shellcode | 2,102 | 1,613 |
| Backdoor | 452 | 452 |
| Analysis | 385 | 385 |
| Worms | 246 | 236 |

The "Raw" column is the publisher's count. The "after" counts are smaller by two separate steps: conflicting rows were removed first, then exact duplicates.

---

## 3. Architecture

### 3.1 End-to-end pipeline

```mermaid
flowchart LR
    A[CICFlowMeter_out.csv<br/>3.54M flows, 84 cols] --> B[prep.py<br/>drop constant cols<br/>drop conflicting labels<br/>deduplicate<br/>parse timestamps]
    B --> C[(flows.parquet<br/>67 features + label<br/>+ split columns)]
    C --> D[baselines.py<br/>LogReg, TF-IDF, XGBoost,<br/>Random forest, MLP]
    C --> E[laya_ft.py build<br/>serialise each flow to text<br/>attach typed question]
    E --> F[laya_ft.py train<br/>fine-tune Laya on H100<br/>fit temperatures]
    F --> G[laya_ft.py eval<br/>val-chosen thresholds<br/>test + benign pool]
    D --> H[results/*.jsonl<br/>summarise.py]
    G --> H
```

### 3.2 Inside Laya

```mermaid
flowchart TB
    S["State (text)<br/>Fwd Seg Size Min=20; Bwd Packets/s=22.84; ..."] --> SEQ
    Q["Typed question<br/>choice: Which category does this network flow belong to?<br/>options: Benign, Analysis, ..., Worms (each with a definition)"] --> SEQ
    SEQ["Token sequence<br/>[CLS] &lt;choice&gt; instructions [SEP] [MASK] Benign [MASK] Analysis ... [MASK] Worms [SEP] state ..."] --> ENC["ModernBERT-large encoder<br/>~421M parameters, bf16"]
    ENC --> MK["Hidden state at each [MASK] option marker"]
    MK --> HEAD["Decision head (2 layers)<br/>one logit per option"]
    HEAD --> T["Divide by fitted temperature<br/>(per question type)"]
    T --> P["Softmax: calibrated probability per option"]
    P --> D1["T2: category = argmax"]
    P --> D2["T1: P(attack) = 1 - P(Benign)"]
    P --> D3["T3: P(DoS) = P(DoS)"]
```

**Why one question.** Each question is a separate pass through the encoder over the whole flow. We first trained with three questions per flow: attack (`noul`), DoS (`noul`) and category (`choice`). The pilot showed that a single `choice` question gives the same quality and is about 2.5 times faster, with all three task scores derived from its probabilities (Section 5.2).

**Training objective.** Laya's own `laya.train.finetune` loop, with the default `rlcd` loss: a GRPO-style term over noisy logit samples rewarded by a proper scoring rule, plus soft cross-entropy. Option order is shuffled each epoch so the model cannot learn a position prior. After training, temperatures are fitted on a held-out calibration slice and written into the checkpoint.

### 3.3 How a flow becomes text

Each flow is written as `feature=value` pairs, in XGBoost-importance order so the most informative features come first. Values use 4 significant digits. One real training row, from `data/sample/laya_train_sample.jsonl`, truncated:

```json
{
  "state": "Fwd Seg Size Min=20; Bwd Packet Length Min=0; Bwd Packets/s=22.84; Total Fwd Packet=10; Bwd Packet Length Max=0; FWD Init Win Bytes=1.638e+04; Packet Length Mean=540.3; ...",
  "questions": {
    "category": {
      "type": "choice",
      "instructions": "Which category does this network flow belong to?",
      "criteria": {
        "Benign": "normal traffic",
        "Analysis": "port scans, spam and HTML file penetration",
        "Backdoor": "bypassing authentication to gain covert remote access",
        "DoS": "making a server or network resource unavailable",
        "Exploits": "exploiting a known software vulnerability",
        "Fuzzers": "sending random data to crash a program or network",
        "Generic": "attacks against block ciphers using collisions",
        "Reconnaissance": "probing and gathering information",
        "Shellcode": "a small code payload used to exploit a vulnerability",
        "Worms": "code that copies itself to spread to other computers"
      }
    }
  },
  "expected": {"category": "Exploits"},
  "y": 4
}
```

**Token cost.** Measured with Laya's tokenizer on 2,000 training flows:

| Features serialised | Mean tokens | 95th percentile |
|---|---|---|
| Top 10 | 88 | 94 |
| Top 20 | 170 | 178 |
| Top 40 | 362 | 386 |
| All 67 | 600 | 639 |

Laya's default input limit is 512 tokens, so we train with `max_len=768`. Latency grows with input length, so the shorter variants are part of the experiment plan.

### 3.4 Target deployment: a two-tier cascade (planned)

```mermaid
flowchart LR
    IN[Flows] --> T1["Tier 1: XGBoost<br/>~0.13 ms per flow, ~5M flows/s batched (CPU)"]
    T1 -->|confident benign| ALLOW[Allow]
    T1 -->|confident attack| BLOCK[Block]
    T1 -->|uncertain band only| T2["Tier 2: fine-tuned Laya<br/>~14 ms per flow on H100"]
    T2 --> CAL["Calibrated probability<br/>threshold set at fixed FPR"]
    CAL --> ACT["Allow / block / escalate"]
```

Laya is about 100 times slower than XGBoost for a single flow (about 14 ms on a GPU against 0.13 ms on a CPU), and roughly 10,000 times slower in batches (Section 5.6), so it cannot score every flow in a flood. In the cascade it sees only the flows that the cheap tier cannot settle. The width of the uncertainty band sets the trade-off between throughput and quality.

---

## 4. Methodology

### 4.1 Splits

Built by `src/prep.py` from the cleaned full file.

| Split | Train | Validation | Test | Held-out benign pool |
|---|---|---|---|---|
| **Random** | 279,401 | 39,916 | 79,833 | 1,503,926 |
| **Time** | 141,135 | 103,137 | 242,330 | 1,416,474 |

- **Random split:** all attacks plus four times as many benign flows (mirroring the publisher's 80/20), stratified 70/10/20 by class.
- **Time split:** train and validation come from 22 Jan and 17 Feb, test from 18 Feb. Validation keeps up to 100,000 benign flows, so a 0.1% FPR threshold rests on about 100 false positives rather than a handful.
- **Benign pool:** every benign flow not used above. It measures the *realised* false positive rate of a validation-chosen threshold on more than a million unseen benign flows.

### 4.2 Tasks

| Task | Question | Positive class |
|---|---|---|
| **T1** | Is this flow an attack? | Any of the 9 attack classes |
| **T2** | Which of the 10 categories is it? | Multi-class |
| **T3** | Is this flow DoS? | DoS only; every other class, attacks included, is negative |

### 4.3 Metrics

- **Detection at a fixed FPR (headline):** the threshold is chosen on **validation** benign flows to hit 1% or 0.1% FPR, then applied unchanged to test. We report test TPR, test FPR and benign-pool FPR.
- AUROC and AUPRC.
- **Calibration:** expected calibration error with 10 bins.
- **T2:** macro-F1, accuracy, per-class recall and the confusion matrix.
- **Laya scores:** thresholds and AUROC use the temperature-scaled **log-odds** of the positive class, not the probability. Near-certain softmax outputs can round to exactly 1.0 and tie at the threshold; this once produced a spurious TPR of 0 on an SR-BH seed. The SR-BH numbers use log-odds. The CIC-UNSW-NB15 Laya numbers were computed on probabilities and have not been re-scored; none of them showed a collapsed TPR.
- **Latency:** p50 and p95 for a single flow (batch of 1), and throughput on a batch of 10,000 (baselines) or the full test set (Laya).

### 4.4 Baselines

| Model | Input | Settings |
|---|---|---|
| Logistic regression | Signed log(1+x), then standardised | `max_iter=2000` |
| TF-IDF + logistic regression | The same `feature=value` text Laya sees; each pair is a token | `min_df=2`, saga solver |
| XGBoost | Raw features | 600 trees, depth 8, learning rate 0.1, subsample 0.8, colsample 0.8, early stopping on validation |
| Random forest | Raw features | 300 trees |
| MLP | Signed log, then standardised | Layers (256, 128), early stopping |

XGBoost, random forest and the MLP run with 5 seeds. Logistic regression and TF-IDF are deterministic, so one run each. Every model is run with and without the three strong single features.

---

## 5. Results so far

### 5.1 Classical baselines (complete)

Values are means over 5 seeds where seeds apply; the standard deviation is shown for the main metric. Raw rows are in `results/baselines_*.jsonl` and a longer write-up is in `results/baselines.md`.

**T1: attack vs benign**

| Split | Model | AUROC | TPR @1% FPR | TPR @0.1% FPR | Pool FPR (target 0.1%) | ECE | p50 latency, 1 flow | Throughput |
|---|---|---|---|---|---|---|---|---|
| random | **XGBoost** | **0.9940** | **0.758 ± 0.003** | **0.395** | 0.0008 | 0.0015 | 3.4 ms | 2.09M/s |
| random | Random forest | 0.9932 | 0.710 ± 0.003 | 0.303 | 0.0009 | 0.0054 | 41.6 ms | 69k/s |
| random | MLP | 0.9925 | 0.699 ± 0.009 | 0.338 | 0.0009 | 0.0028 | 1.5 ms | 380k/s |
| random | TF-IDF + LR | 0.9915 | 0.676 | 0.228 | n/a | 0.0060 | 0.7 ms | 11k/s |
| random | Logistic regression | 0.9892 | 0.542 | 0.149 | 0.0009 | 0.0084 | 1.5 ms | 1.02M/s |
| time | **XGBoost** | **0.9887** | **0.836 ± 0.004** | **0.419** | 0.0014 | 0.0262 | 3.7 ms | 2.07M/s |
| time | Random forest | 0.9869 | 0.819 ± 0.003 | 0.271 | 0.0010 | 0.0248 | 39.0 ms | 113k/s |
| time | MLP | 0.9856 | 0.769 ± 0.016 | 0.350 | 0.0015 | 0.0282 | 1.3 ms | 526k/s |

**T3 (DoS vs rest) and T2 (10-class), best models**

| Split | T3 AUPRC | T3 TPR @1% FPR | T2 macro-F1 | T2 accuracy |
|---|---|---|---|---|
| random | 0.474 (RF) | 0.553 (RF) | 0.575 (RF) | 0.925 (XGB) |
| time | 0.416 (RF) | 0.698 (XGB) | 0.541 (RF) | 0.905 (XGB) |

**What the baselines show**

1. **Duplicates inflate results.** XGBoost catches 88.0% of attacks at 1% FPR on the publisher's `Data.csv` with a random split, but 75.8% once duplicates are removed.
2. **Very low FPR is the hard regime.** AUROC is 0.994, yet only about 40% of attacks are caught at 0.1% FPR.
3. **Removing the strong single features changes almost nothing.** Every metric moves by 0.02 or less. Their information is duplicated in other features, so their removal does not prove the models learned attack behaviour.
4. **Shifting to a later day hurts calibration.** On the time split, XGBoost's ECE is about 17 times higher (0.0015 to 0.026), and a 0.1%-FPR threshold realises 0.13-0.16% on the pool.
5. **DoS is the hardest decision:** best AUPRC 0.47, against 0.97 for attack vs benign.

Latency columns in 5.1-5.3 for XGBoost (3.4 ms, 2.09M/s) were measured through the scikit-learn `predict_proba` wrapper and are dominated by its overhead. The native-predictor figures in Section 5.6 supersede them.

### 5.2 Laya pilot runs

Random split. "10%" means 10% of the training rows, one epoch. All timings are on an idle H100.

| Model | T1 AUROC | T1 TPR @1% FPR | T1 TPR @0.1% FPR | T1 ECE | T3 AUPRC | T2 macro-F1 | Latency, 1 flow | Throughput |
|---|---|---|---|---|---|---|---|---|
| Laya base, zero-shot (3 questions) | 0.742 | 0.057 | 0.009 | 0.667 | 0.011 | 0.014 | 58 ms* | 33 flows/s* |
| Laya, 3 questions, 10% data, 1 epoch | 0.987 | 0.600 | 0.139 | 0.010 | 0.073 | 0.263 | 21 ms | 79 flows/s |
| **Laya, 1 question, 10% data, 1 epoch** | **0.988** | 0.564 | **0.250** | **0.007** | 0.068 | **0.271** | **14 ms** | **199 flows/s** |
| XGBoost, for reference | 0.994 | 0.758 | 0.395 | 0.0015 | 0.442 | 0.570 | 3.4 ms (CPU) | 2.09M/s |

\* The zero-shot run was measured on a GPU shared with other users, so its timing is not comparable.

**What the pilots show**

- **Zero-shot Laya cannot read numeric flows.** It labels almost everything "Exploits". Fine-tuning is essential.
- **Fine-tuning works quickly.** One epoch on 10% of the data lifts T1 AUROC from 0.74 to 0.988.
- **One question matches three** and is 2.5 times faster, so all further runs use one.
- **Rare classes are the remaining gap.** After the short pilot, Laya has zero recall on Analysis, Backdoor, DoS, Generic, Shellcode and Worms, which explains the low T3 and T2 scores. The full runs use 10 times the data and 3 epochs.
- **Latency.** 14 ms per flow on the H100 is better than the vendor's ~40 ms on a T4. Against XGBoost's native predictor it is about 100 times slower (Section 5.6).

### 5.3 Laya, full fine-tune (1 question, full training set, 3 epochs, seed 0)

Training took 3.6 h (random split, 279k flows) and 1.8 h (time split, 141k flows) on one H100. Results files: `results/laya/laya_1q_full_*_s0.json`. These are single-seed results; the baselines are 5-seed means.

**T1: attack vs benign, Laya against the baselines**

| Split | Model | AUROC | TPR @1% FPR | TPR @0.1% FPR | Test FPR (target 1%) | Pool FPR (target 0.1%) | ECE | p50 latency, 1 flow |
|---|---|---|---|---|---|---|---|---|
| random | XGBoost | **0.9940** | **0.758** | **0.395** | 0.009 | 0.0008 | **0.0015** | 3.4 ms (CPU) |
| random | **Laya** | 0.9907 | 0.686 | 0.369 | 0.010 | 0.0008 | 0.0047 | 15.4 ms (H100) |
| random | MLP | 0.9925 | 0.699 | 0.338 | 0.010 | 0.0009 | 0.0028 | 1.5 ms |
| random | Random forest | 0.9932 | 0.710 | 0.303 | 0.009 | 0.0009 | 0.0054 | 41.6 ms |
| time | XGBoost | **0.9887** | **0.836** | **0.419** | 0.026 | 0.0014 | **0.0262** | 3.7 ms |
| time | **Laya** | 0.9866 | 0.774 | 0.380 | 0.026 | 0.0013 | 0.0333 | 21.8 ms |
| time | MLP | 0.9856 | 0.769 | 0.350 | 0.026 | 0.0015 | 0.0282 | 1.3 ms |
| time | Random forest | 0.9869 | 0.819 | 0.271 | 0.027 | 0.0010 | 0.0248 | 39.0 ms |

**T3 and T2**

| Split | Model | T3 AUPRC | T3 TPR @1% FPR | T2 macro-F1 | T2 accuracy |
|---|---|---|---|---|---|
| random | Best baseline | **0.474** (RF) | **0.553** (RF) | **0.575** (RF) | **0.925** (XGB) |
| random | **Laya** | 0.209 | 0.303 | 0.405 | 0.910 |
| time | Best baseline | **0.416** (RF) | **0.698** (XGB) | **0.541** (RF) | **0.905** (XGB) |
| time | **Laya** | 0.155 | 0.630 | 0.359 | 0.893 |

Laya's recall per class on the random split:

| Class | Benign | Analysis | Backdoor | DoS | Exploits | Fuzzers | Generic | Recon | Shellcode | Worms |
|---|---|---|---|---|---|---|---|---|---|---|
| Recall | 0.959 | 0.013 | 0.000 | 0.029 | 0.784 | 0.920 | 0.613 | 0.515 | 0.164 | 0.000 |

**What the full runs show**

1. **XGBoost stays best on every task and split.** This matches our expectation that numeric flow features favour tree ensembles.
2. **At the strictest operating point, seed 0 looked second-best.** At 0.1% FPR, this single seed caught 36.9% (random) and 38.0% (time) of attacks. Over 5 seeds (Section 5.5) the time-split figure falls to 34.2%, level with the MLP. Use Section 5.5 for any claim.
3. **Laya's calibration does not hold up better than the baselines' on a later day.** On the time split, its ECE is 0.033 against 0.026 for XGBoost. Every model's 1%-FPR threshold realises about 2.6% FPR on the 18 Feb test day, so the threshold drift comes from the data shift, not from Laya.
4. **Laya misreads DoS as Exploits.** 545 of 860 DoS test flows are predicted as Exploits, giving DoS recall of 0.029. That drives the low T3 and T2 scores. The baselines confuse these two classes too, though less often.
5. **Rare classes are still near zero:** Analysis, Backdoor, Worms and Shellcode. The training loss has no class weighting, and these classes are 0.1-0.6% of training flows.
6. **Speed:** 15-22 ms per flow and about 198 flows/s batched on an H100. XGBoost takes 0.13-0.17 ms per flow on a CPU with its native predictor; Section 5.6 has the clean benchmark.

### 5.4 Laya with rare-class oversampling

Laya's training loop has no class weighting, so `laya_ft.py train --oversample 5000` resamples each attack class (with replacement) up to min(5,000, 20 x its count). On the random split this takes Worms from 165 to 3,300, Analysis from 269 to 5,000 and DoS from 3,009 to 5,000. Everything else is unchanged: 1 question, full data, 3 epochs, seed 0. Results files: `results/laya/laya_1q_full_oversample_*_s0.json`.

| Split | Laya variant | T2 macro-F1 | T2 accuracy | T1 TPR @1% FPR | T1 TPR @0.1% FPR | T1 ECE | T3 AUPRC |
|---|---|---|---|---|---|---|---|
| random | plain | 0.405 | 0.910 | 0.686 | **0.369** | **0.0047** | 0.209 |
| random | **oversampled** | **0.554** | **0.916** | 0.681 | 0.305 | 0.0066 | 0.204 |
| random | best baseline | 0.575 (RF) | 0.925 (XGB) | 0.758 (XGB) | 0.395 (XGB) | 0.0015 (XGB) | 0.474 (RF) |
| time | plain | 0.359 | **0.893** | **0.774** | **0.380** | **0.0333** | 0.155 |
| time | **oversampled** | **0.515** | 0.868 | 0.732 | 0.334 | 0.0474 | 0.165 |
| time | best baseline | 0.541 (RF) | 0.905 (XGB) | 0.836 (XGB) | 0.419 (XGB) | 0.0262 (XGB) | 0.416 (RF) |

Per-class recall, random split:

| Class | Benign | Analysis | Backdoor | DoS | Exploits | Fuzzers | Generic | Recon | Shellcode | Worms |
|---|---|---|---|---|---|---|---|---|---|---|
| plain | 0.959 | 0.013 | 0.000 | 0.029 | 0.784 | 0.920 | 0.613 | 0.515 | 0.164 | 0.000 |
| oversampled | 0.972 | **0.610** | **0.484** | **0.133** | 0.743 | 0.823 | 0.654 | 0.524 | **0.461** | **0.521** |

**What oversampling shows**

1. **It fixes categorisation.** Macro-F1 rises from 0.405 to 0.554 (random split) and from 0.359 to 0.515 (time split), within 0.02-0.03 of the best tree model. The rare classes go from about zero recall to 0.46-0.61.
2. **It costs strict-threshold detection and calibration.** T1 TPR at 0.1% FPR falls from 0.369 to 0.305 (random) and from 0.380 to 0.334 (time). ECE also worsens. The duplicated rare-class flows make the model less certain on the benign/attack boundary. Duplicates may also have leaked into Laya's calibration slice.
3. **DoS is still mostly predicted as Exploits** (457 of 860 on the random split), so DoS detection does not improve. These two classes likely overlap at the flow-feature level; the tree models confuse them too.
4. **Practical reading:** use the plain checkpoint for the block/allow decision (T1), and the oversampled one when the attack type matters (T2).

---

### 5.5 Five-seed Laya results (final)

Every Laya configuration below was trained with seeds 0-4 on the same splits, as were the baselines. The cells show the mean ± standard deviation over 5 seeds. Per-seed files are in `results/laya/seeds/`, and `src/laya_summary.py` regenerates the summary in `results/laya/seed_summary.txt`.

**T1: attack vs benign**

| Split | Model | AUROC | TPR @1% FPR | TPR @0.1% FPR | Pool FPR (target 0.1%) | ECE |
|---|---|---|---|---|---|---|
| random | XGBoost | **0.9940** | **0.758 ± 0.003** | **0.395 ± 0.008** | 0.0008 | **0.0015** |
| random | Laya, plain | 0.9910 ± 0.0012 | 0.693 ± 0.023 | 0.356 ± 0.009 | 0.0007 | 0.0044 |
| random | Laya, oversampled | 0.9914 ± 0.0010 | 0.676 ± 0.020 | 0.345 ± 0.023 | 0.0007 | 0.0067 |
| random | MLP | 0.9925 | 0.699 ± 0.009 | 0.338 ± 0.024 | 0.0009 | 0.0028 |
| random | Random forest | 0.9932 | 0.710 ± 0.003 | 0.303 ± 0.020 | 0.0009 | 0.0054 |
| time | XGBoost | **0.9887** | **0.836 ± 0.004** | **0.419 ± 0.011** | 0.0014 | **0.0262** |
| time | Laya, plain | 0.9823 ± 0.0026 | 0.740 ± 0.021 | 0.342 ± 0.027 | 0.0014 | 0.0375 |
| time | Laya, oversampled | 0.9809 ± 0.0021 | 0.724 ± 0.027 | 0.313 ± 0.045 | 0.0015 | 0.0458 |
| time | MLP | 0.9856 | 0.769 ± 0.016 | 0.350 ± 0.012 | 0.0015 | 0.0282 |
| time | Random forest | 0.9869 | 0.819 ± 0.003 | 0.271 ± 0.002 | 0.0010 | 0.0248 |

**T3 (DoS) and T2 (10-class)**

| Split | Model | T3 AUPRC | T3 TPR @1% FPR | T2 macro-F1 | T2 accuracy |
|---|---|---|---|---|---|
| random | Best baseline | **0.474** (RF) | **0.553** (RF) | **0.575** (RF) | **0.925** (XGB) |
| random | Laya, plain | 0.204 ± 0.028 | 0.286 ± 0.024 | 0.394 ± 0.016 | 0.910 ± 0.004 |
| random | Laya, oversampled | 0.231 ± 0.038 | 0.333 ± 0.043 | 0.555 ± 0.033 | 0.912 ± 0.007 |
| time | Best baseline | **0.416** (RF) | **0.698** (XGB) | **0.541** (RF) | **0.905** (XGB) |
| time | Laya, plain | 0.115 ± 0.023 | 0.576 ± 0.041 | 0.317 ± 0.025 | 0.875 ± 0.010 |
| time | Laya, oversampled | 0.176 ± 0.054 | 0.601 ± 0.053 | 0.476 ± 0.065 | 0.862 ± 0.012 |

**Conclusions**

1. **XGBoost is best on every task and split.** At 0.1% FPR it leads Laya by 4 points (random split) and 8 points (time split), well outside the seed spread.
2. **Laya sits with the MLP, not clearly above it.** At 0.1% FPR on the random split, Laya (0.356 ± 0.009) edges the MLP (0.338 ± 0.024), but the two overlap. On the time split they are level (0.342 against 0.350). Laya beats random forest, TF-IDF and logistic regression at this operating point on both splits.
3. **Oversampling reliably helps categorisation, and only categorisation.** It raises T2 macro-F1 by about 0.16 on both splits and lifts DoS detection a little. It costs some T1 detection and calibration, and roughly doubles seed-to-seed variance on the time split.
4. **Calibration under a time shift is not better than the baselines'.** Laya's ECE on the time split is 0.038-0.046, against 0.025-0.028 for the tree models and the MLP.
5. **Latency from these runs is not reliable.** Per-flow p50 ranged from about 10 to 40 ms between runs, because other users share the GPUs. A dedicated latency benchmark on an idle GPU is still to be done; the single-flow figures earlier in this README come from runs on idle GPUs.

### 5.6 Input length and a clean latency benchmark

**Shorter inputs.** These runs retrain Laya, plain variant on the random split, on only the top-k features by XGBoost importance. Each is a single seed (seed 0). The full-feature row is the 5-seed mean. Result files: `results/laya/laya_1q_top*_random_s0.json`.

| Input | Mean tokens | T1 AUROC | T1 TPR @1% FPR | T1 TPR @0.1% FPR | T1 ECE | T2 macro-F1 | Training time (3 epochs, H100) |
|---|---|---|---|---|---|---|---|
| All 67 features (5 seeds) | 603 | 0.9910 | 0.693 ± 0.023 | 0.356 ± 0.009 | 0.0044 | 0.394 | 3.6 h |
| Top 40 | 363 | 0.9920 | 0.685 | 0.342 | 0.0044 | 0.401 | 3.7 h* |
| **Top 20** | 171 | **0.9924** | 0.689 | 0.341 | **0.0030** | 0.382 | 1.5 h |
| Top 10 | 89 | 0.9902 | 0.677 | 0.316 | 0.0040 | 0.354 | 1.2 h |

\* The top-40 run likely shared its GPU with another user's job, so its training time is not comparable.

**Latency benchmark.** `laya_ft.py bench`, output in `results/laya/bench.json`. Each Laya call covers the full path: tokenisation, building the question, the forward pass, and temperature plus softmax. GPU runs used one H100 that was idle at the start, confirmed by `nvidia-smi` before and after. XGBoost is the same T1 model (189 trees) called through the native `inplace_predict`.

| Model | Single flow p50, GPU | Single flow p95, GPU | Single flow p50, CPU | Best batched throughput |
|---|---|---|---|---|
| Laya, all 67 features | 16.1 ms | 22.1 ms | 394 ms | 199 flows/s (GPU) |
| Laya, top 40 | 33.8 ms† | 38.6 ms† | 247 ms | 256 flows/s (GPU) |
| Laya, top 20 | 13.7 ms | 14.6 ms | 179 ms | 257 flows/s (GPU) |
| Laya, top 10 | 13.7 ms | 30.2 ms | 144 ms | 410 flows/s (GPU) |
| **XGBoost, 1 CPU thread** | | | **0.17 ms** | 0.43M flows/s |
| **XGBoost, 16 CPU threads** | | | **0.13 ms** | **5.27M flows/s** |

† Out of line with the other rows and with the top-40 model's 15 ms in its own evaluation run. This is probably interference; re-measure before citing.

**What it shows**

1. **20 features are enough.** Top-20 Laya matches the full-input model within the full model's seed spread, except at 0.1% FPR (0.341 against 0.356 ± 0.009). It is the best-calibrated variant, and it trains in under half the time. Top 10 is noticeably worse at 0.1% FPR (0.316).
2. **On a GPU, single-flow latency does not shrink with input length.** It stays around 13-16 ms from 89 to 603 tokens. At batch size 1 the cost is fixed per-call overhead: Python preprocessing, building the question head, and launching kernels. Shorter inputs help only on the CPU (394 ms down to 144 ms) and in batched throughput (199 up to 410 flows/s).
3. **Throughput is capped by preprocessing, not by the GPU.** Throughput barely rises with batch size and tops out at a few hundred flows a second. Tokenisation and item construction are pure Python, one flow at a time.
4. **XGBoost is about 100 times faster per flow and 10,000 times faster in batches.** That is 0.13 ms against about 14 ms, and 5.3M against about 400 flows/s. The earlier "3.4 ms" XGBoost figure was scikit-learn wrapper overhead.
5. **Engineering would narrow the gap without closing it:** batched tokenisation, caching the question head, ONNX or TensorRT export, CUDA graphs. Laya's repo ships ONNX export and a TileLang fast path that we have not used. Even a 10x improvement would leave Laya about 10 times slower than XGBoost per flow.

## 5b. Second dataset: raw HTTP requests (SR-BH 2020)

Laya reads text, and CIC-UNSW-NB15 gives it only numbers. To test it on text, we added **SR-BH 2020** ([Harvard Dataverse, doi:10.7910/DVN/OGOIXX](https://doi.org/10.7910/DVN/OGOIXX), CC0).

The dataset holds 907,814 HTTP requests to a WordPress honeypot over 12 days in July 2020. They were tagged by ModSecurity CRS 3.3 and then manually reviewed. Each request carries 13 CAPEC attack labels. After cleaning, SQL injection makes up 66% of the attacks.

**Model input.** The request only: method, URL, protocol, request headers and body. A sample is in `data/sample/srbh_laya_train_sample.jsonl`. We exclude IPs, ports, timestamps and response fields: a WAF would not have them, or they leak the outcome. Requests average 248 Laya tokens, and only 0.16% exceed the 512-token limit.

**Task.** T1 only, attack vs normal, asked as one `noul` question: *"Is this HTTP request an attack on the web server?"*

**Preparation** (`src/srbh_prep.py`)

| Step | Normal | Attack |
|---|---|---|
| Raw rows | 525,195 | 382,619 |
| After removing 2,322 conflicting rows and exact duplicates of the request text | 171,349 | 371,358 |

**Splits**

| Split | Train | Validation | Test | Benign pool |
|---|---|---|---|---|
| Random (stratified 70/10/20) | 379,894 | 54,271 | 108,542 | none |
| Time: train on 17-18 Jul, test on 19 Jul | 427,869 | 47,542 | 46,007 | 21,287 normal requests from 20 Jul onwards |

All attacks fall on 17-19 Jul; the later days contain only normal traffic. That is why the time split tests on 19 Jul and uses the later days as an unseen benign pool.

**Results.** Laya: 3 seeds on the random split, 5 on the time split. Time-split seed 1 diverged to NaN in fp16 and was rerun in fp32 (`--no-amp`). Char-XGBoost: 3 seeds. Laya is scored on log-odds (Section 4.3). Per-seed files are in `results/srbh/seeds/`.

| Split | Model | AUROC | TPR @1% FPR | TPR @0.1% FPR | Test FPR (target 0.1%) | Pool FPR (target 0.1%) | ECE | p50 latency, 1 request |
|---|---|---|---|---|---|---|---|---|
| random | TF-IDF char 2-5 + XGBoost | **0.9999** | **0.9988** | **0.992 ± 0.001** | 0.0006 | | 0.0028 | 1.4 ms (CPU) |
| random | **Laya** | 0.9997 ± 0.0001 | 0.9986 | 0.978 ± 0.019 | 0.0007 | | **0.0022** | 13.1 ms (GPU) |
| random | TF-IDF char + linear SVM | 0.9994 | 0.9962 | 0.866 | 0.0011 | | n/a | 1.0 ms |
| random | TF-IDF word + LR | 0.9957 | 0.9582 | 0.708 | 0.0011 | | 0.0047 | 0.6 ms |
| random | TF-IDF char + LR | 0.9932 | 0.9094 | 0.460 | 0.0011 | | 0.0140 | 1.0 ms |
| time | **Laya** | **0.875 ± 0.036** | 0.751 ± 0.082 | 0.695 ± 0.088 | 0.087 ± 0.056 | 0.0 | 0.211 ± 0.056 | 13.3 ms (GPU) |
| time | TF-IDF char 2-5 + XGBoost | 0.842 ± 0.004 | **0.833** | 0.658 | 0.207 | 0.0 | **0.183** | 1.7 ms |
| time | TF-IDF char + linear SVM | 0.812 | 0.621 | 0.467 | 0.0013 | 0.0 | n/a | 1.6 ms |
| time | TF-IDF word + LR | 0.811 | 0.544 | 0.384 | 0.0008 | 0.0 | 0.255 | 0.6 ms |
| time | TF-IDF char + LR | 0.801 | 0.509 | 0.369 | 0.0000 | 0.0 | 0.239 | 1.3 ms |

Laya's per-seed AUROC on the time split: 0.913, 0.877 (fp32 rerun), 0.831, 0.846, 0.905.

**What it shows**

1. **On a random split the task is nearly solved.** Character n-grams with XGBoost reach AUROC 0.9999 and catch 99.2% of attacks at 0.1% FPR. Laya is a close second (97.8% ± 1.9), ahead of every linear text model and the best calibrated (ECE 0.0022). The labels came from ModSecurity's pattern rules, which character n-grams learn well.
2. **When tested on a later day, Laya ranks attacks better on average, but the margin is not statistically secure.**
   - Laya's AUROC is 0.875 ± 0.036 against 0.842 ± 0.004 for char-XGBoost. Four of five seeds are above XGBoost's mean; the worst (0.831) is just below it.
   - With 5 against 3 seeds, a Welch t-test gives p ≈ 0.1. The gain is suggestive, not established.
   - Laya varies far more between seeds than XGBoost does, and its calibration on the shifted day is worse (ECE 0.211 against 0.183).
   - Its threshold-based TPRs are not comparable with XGBoost's, because the same 0.1% target realised different test FPRs (8.7% against 20.7%). Label noise on the test day (next point) distorts those numbers further. AUROC is the fairer comparison here.
3. **Many of the 19-Jul "false positives" look like mislabelled attacks.** Validation-chosen thresholds flag 1-21% of 19-Jul *normal* requests, depending on the model and seed. Of the 2,485 normal requests that Laya seed 0 scores above 0.9, the ones we read include OWASP ZAP probes (`URL='http://...owasp.org'`), null-byte paths (`/%00/`), `TRACE` requests, and backup-file scanning (`.../Copy%20of...`). These are scanner traffic labelled *Normal*, consistent with a 2025 report of 48,522 mislabelled malicious requests in SR-BH. The test FPR on 19 Jul therefore overstates true false alarms. On the later-day benign pool, every model's FPR is 0.
4. **Speed is unchanged.** Laya needs about 13 ms per request on an H100, against 0.6-1.7 ms on CPU for the text baselines.

### 5b.1 Label noise in SR-BH and its correction

`src/srbh_flag.py` applies 11 fixed attack and scanner signatures to the request text. They were written before looking at any model output: ZAP markers, scanner user agents, null bytes, TRACE/TRACK, path traversal, sensitive files, backup-file probes, SQL injection, XSS, command injection and CRLF.

**27.7% of all Normal requests match at least one rule.** Several rules fire far more often on Normal requests than on attacks, which cannot happen with correct labels:
- ZAP markers: 15.7% of Normal against 0.7% of attacks.
- Command injection: 6.7% against 0.3%.
- XSS: 1.2% against 0.1%.

Full rates and examples are in `results/srbh/clean/flags_report.json`.

The rules are imprecise, so flagged Normal requests are **removed**, not relabelled. We evaluate two variants:
- **clean-eval:** removed from validation, test and pool only. Existing models are re-scored from their saved predictions with `src/srbh_rescore.py`.
- **clean-all:** also removed from training, and every model retrained.

Laya seeds 0 and 2 of clean-all diverged to NaN in fp16 and were retrained with `--bf16`.

| Time split | Labels | Laya AUROC | XGBoost AUROC | Laya TPR @0.1% / realised FPR | XGBoost TPR @0.1% / realised FPR |
|---|---|---|---|---|---|
| | published | 0.875 ± 0.036 (5) | 0.842 ± 0.004 (3) | **0.695 / 0.087** | 0.658 / 0.207 |
| | clean-eval | 0.903 ± 0.032 (5) | 0.882 ± 0.003 (3) | **0.675 / 0.025** | 0.618 / 0.096 |
| | clean-all | 0.900 ± 0.020 (3) | 0.880 ± 0.008 (3) | **0.687 / 0.013** | 0.618 / 0.072 |

**Reading it**

1. **Cleaning lifts every model.** XGBoost's AUROC gains as much as Laya's.
2. **Ranking (AUROC):** Laya's lead is about 2 points, not statistically secure (Welch p ≈ 0.2).
3. **Threshold transfer:** a consistent Laya advantage. With the 0.1%-FPR threshold chosen on 17-18 Jul, Laya catches more attacks on 19 Jul *and* raises 2-6 times fewer false alarms, under all three labelings.
4. **Random split, clean-eval:** Laya 0.990 ± 0.005 against XGBoost 0.992 at 0.1% FPR.

The paper draft built from these results is `docs/paper-draft.pdf`.

## 6. Repository layout

```
laya-ids-showcase/
├── README.md                 this file
├── requirements.txt          Python dependencies (torch installed separately)
├── setup_env.sh              creates the conda env, installs Laya, caches the weights
├── src/
│   ├── explore.py            schema, hygiene, duplicates, leakage probe, quick XGBoost, token cost
│   ├── prep.py               cleaning, deduplication, random/time splits, benign pool -> flows.parquet
│   ├── baselines.py          5 classical models x 3 tasks x {with, without strong features} x seeds
│   ├── summarise.py          mean ± std tables from the results JSONL files
│   └── laya_ft.py            build (flows -> typed-question JSONL), train (Laya fine-tune), eval (metrics + latency)
├── jobs/                     PBS job scripts (cluster with a `workq` CPU queue and a `gpu` queue)
│   ├── explore.pbs
│   ├── prep.pbs
│   ├── baselines.pbs         qsub -v SPLIT=random|time
│   ├── laya_build.pbs
│   └── laya_gpu.pbs          generic GPU runner: qsub -v CMD="...",CMD2="...",CMD3="..."
├── data/sample/              100-row samples of the dataset and 3 serialised Laya rows
└── results/
    ├── explore_report.json   exploration output (includes the XGBoost importance order)
    ├── prep_report.json      cleaning counts, class-by-day table, split sizes
    ├── features.json         the 67 features used
    ├── baselines_random.jsonl, baselines_time.jsonl   one row per baseline run
    ├── baselines.md          baseline write-up
    └── laya/                 Laya evaluation JSONs (zero-shot and pilots)
```

---

## 7. Reproducing the pipeline

### 7.1 Environment

```bash
bash setup_env.sh
```

On a cluster whose compute nodes have no internet, run this on the login node. It caches the Laya weights, and jobs then set `HF_HUB_OFFLINE=1`.

### 7.2 Data

Register at the CIC dataset page, download `CICFlowMeter_out.csv`, `Data.csv`, `Label.csv` and `Readme.txt`, and put them in `data/`. To try the code without the full download, point the scripts at the samples, renamed to the expected file names.

### 7.3 Run each step directly

```bash
python src/explore.py data
python src/prep.py data prep results/explore_report.json
python src/baselines.py prep random results/baselines_random.jsonl
python src/baselines.py prep time results/baselines_time.jsonl
python src/summarise.py results/baselines_*.jsonl

python src/laya_ft.py build prep random laya_data/random_cat --questions category
python src/laya_ft.py train laya_data/random_cat ckpt/rand_cat_s0 --epochs 3 --seed 0
python src/laya_ft.py eval  laya_data/random_cat ckpt/rand_cat_s0
python src/laya_ft.py eval  laya_data/random_cat base --max-len 768 --pool-n 20000   # zero-shot
```

### 7.4 On a PBS cluster

Submit from the repository root, so that `$PBS_O_WORKDIR` resolves correctly:

```bash
qsub jobs/explore.pbs
qsub jobs/prep.pbs
qsub -v SPLIT=random -o logs/baselines_random.out -e logs/baselines_random.err jobs/baselines.pbs
qsub -v SPLIT=time   -o logs/baselines_time.out   -e logs/baselines_time.err   jobs/baselines.pbs
qsub -N laya-rand -o logs/rand.out -e logs/rand.err \
     -v CMD="train laya_data/random_cat ckpt/rand_cat_s0 --epochs 3 --seed 0",CMD2="eval laya_data/random_cat ckpt/rand_cat_s0" \
     jobs/laya_gpu.pbs
```

`laya_gpu.pbs` sets `CUDA_VISIBLE_DEVICES` to the least-utilised GPU with more than 30 GB free on its node. On a shared node, this avoids landing on a GPU another user is saturating.

### 7.5 Compute used

| Step | Resources requested | Measured |
|---|---|---|
| Exploration | 32 CPU cores, 64 GB | not recorded |
| Prep | 32 cores, 128 GB | not recorded |
| Baselines, one split (102 runs) | 32 cores, 128 GB | not recorded |
| Laya, 1 question, 10% data, 1 epoch | 1x H100, 16 cores | 8.3 minutes |
| Laya scoring, 1 question | 1x H100 | about 200 flows/s |

---

## 8. Roadmap

- [x] Dataset exploration, cleaning and deduplication
- [x] Random and time splits with a held-out benign pool
- [x] Classical baselines on 3 tasks, 5 seeds, with and without the strong features
- [x] Laya zero-shot and pilot fine-tunes; one question chosen over three
- [x] Full Laya fine-tunes, both splits (seed 0)
- [x] Rare-class oversampling for Laya (fixes T2, costs low-FPR T1)
- [x] 5 seeds for every Laya configuration
- [x] Input-length variants (top 10 / 20 / 40 features), seed 0
- [x] Latency benchmark on an idle GPU, with XGBoost's native predictor
- [x] Second dataset with raw HTTP text (SR-BH 2020): baselines and Laya seed 0
- [x] SR-BH Laya seeds (3 random, 5 time)
- [x] Signature-based label cleaning for SR-BH (clean-eval and clean-all), all models re-scored or retrained
- [x] Paper draft (`docs/paper-draft.pdf`)
- [ ] Faster Laya inference (batched tokenisation, ONNX export) to measure the engineering ceiling
- [ ] SecureBERT fine-tuned as a same-size encoder baseline
- [ ] Robustness: swap category names against their definitions at test time; perturb timing features
- [ ] Cross-dataset test on corrected CIC-IDS2017 (same CICFlowMeter feature family)
- [ ] Two-tier cascade evaluation: escalation rate vs end-to-end TPR and throughput
- [ ] Paper write-up

---

## 9. References

- H. Mohammadian, A. H. Lashkari, A. Ghorbani. *Poisoning and Evasion: Deep Learning-Based NIDS under Adversarial Attacks.* PST 2024. (CIC-UNSW-NB15)
- N. Moustafa, J. Slay. *UNSW-NB15: a comprehensive data set for network intrusion detection systems.* MilCIS 2015.
- Laya: [github.com/NandhaKishorM/laya](https://github.com/NandhaKishorM/laya), [huggingface.co/convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya). Apache-2.0.
- B. Warner et al. *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder* (ModernBERT). 2024.
- G. Engelen, V. Rimmer, W. Joosen. *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study.* IEEE SPW 2021.
- D. Arp et al. *Dos and Don'ts of Machine Learning in Computer Security.* USENIX Security 2022.

**Data use.** UNSW-NB15 and CIC-UNSW-NB15 are distributed for research. The 100-row samples are included for illustration only; cite the publishers above when using the data.
