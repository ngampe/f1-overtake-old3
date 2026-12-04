# Telemetry-Based Detection and Prediction of Formula 1 Overtaking Events

Nina Gampe, Rochester Institute of Technology
IDAI.780.01 Capstone Project

Given an overtake attempt in a Formula 1 race, can we predict from telemetry before the attempt starts whether it will succeed. This repository contains the following: event detection from FastF1 data, four baselines, and a ReAct tuning agent.

![Framework](report/fig_framework.png)


## Task and data

- **Source:** [FastF1](https://github.com/theOehrly/Fast-F1), 2023 and 2024 race sessions. 46 races, 24 circuits.
- **Attempt:** starts when the attacker is within 1.0 s of the car ahead and no earlier attempt is still open. It is followed for 40 s and counts as a **success** only if the attacker takes the position and holds it for 5 s. Only green-flag laps are used. Lap 1, pit laps, lapped defenders and attempts with a pit stop in the window are excluded.
- **Size:** 23,332 attempts, 7.0% successful ( see `report/table_dataset.md`).
- **Features (17).** Sixteen are measured at or before the start of the attempt: gap (s, m), closing speed, attacker speed and speed difference, DRS eligible/on, tyre compound and age for both cars and their differences, lap number, laps remaining and race progress.
- **Splits:** whole circuits go to train (15), validation (4) or test (5), so test circuits are unseen. This is repeated for five seeds (0-4) and results are reported as mean ± sd.
- **Metrics:** PR-AUC, ROC-AUC, F1 at a validation-chosen threshold, expected calibration error (ECE).

## Repository layout

```
.
├── baseline.py            # data download and event detection, baselines, evaluation, report
├── agent.py               # Gemini ReAct tuning agent
├── diagnose.py            # label validation check
├── shap_analysis.py       # SHAP feature attributions
├── data/                  # processed attempts
├── results_seed0..4/      # baseline run
├── results_agent/         # agent runs
│   └── ckpt/              # saved XGBoost models
├── results_shap/          # SHAP tables and figures
├── report/                # baseline tables and figures
├── docs/                  # figures used in this README
├── scripts/reproduce.sh   # test, baselines, agent, demo, shap
├── requirements.txt       # direct dependencies
└── requirements-lock.txt  # exact versions from a clean environment
```

## Installation

Python 3.11 or newer is recommended.

```bash
git clone https://github.com/ngampe/f1-overtake.git
cd f1-overtake
python -m venv .venv
source .venv/bin/activate         
pip install -r requirements.txt    
```

On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`

## Data preparation

The processed attempt files are already in `data/`

To rebuild them from scratch:

```bash
python baseline.py build --years 2023 2024 --rounds all
```

`build` downloads each race, detects overtake attempts, labels them, and writes `data/events_<year>_<round>.csv`. Re-running skips races already built

## Usage

quick checks:

```bash
bash scripts/reproduce.sh test      # unit tests for event detection
python baseline.py run --synthetic --out results_test   # smoke test on fake data
```

**Baselines (chkpt 2).** Trains and tests the four baselines on five circuit splits:

```bash
bash scripts/reproduce.sh baselines
# equivalent to, for each seed s in 0..4:
#   python baseline.py run --data-dir data --out results_seed$s --seed $s
# then:
#   python baseline.py report --results "results_seed*" --data-dir data --out report
```

**ReAct tuning agent (chkpt 3).** Runs the agent three times per split, plus grid search and Optuna under the same objective, and writes logs, checkpoints and tables to `results_agent/`
```bash
export GEMINI_API_KEY=...        
export GEMINI_MODEL=gemini-3.8-flash   
bash scripts/reproduce.sh agent
```

**Batch demo.** loads a saved checkpoint and scores a class-balanced batch of ten events from circuits the model didn't see during training:

```bash
bash scripts/reproduce.sh demo
# or: python agent.py demo --seed 0 --n 10 [--method agent_run0 | optuna | grid]
```

Each row shows the circuit, the two car numbers, gap, DRS state, the predicted success probability, the yes/no call and the true outcome.

## Results

All numbers are on held-out circuits. For the agent, the three runs within each split are averaged first, so every row has the same five-split basis.

| Method | PR-AUC | ROC-AUC | F1 | ECE |
|---|---|---|---|---|
| Gap heuristic | 0.348 ± 0.068 | 0.831 ± 0.033 | 0.360 ± 0.052 | n/a |
| Logistic regression | 0.425 ± 0.125 | 0.859 ± 0.039 | 0.442 ± 0.088 | 0.018 ± 0.014 |
| XGBoost (grid search, 36 configs) | 0.433 ± 0.128 | 0.863 ± 0.041 | 0.443 ± 0.085 | 0.024 ± 0.010 |
| XGBoost (Optuna, 30 trials) | **0.446 ± 0.114** | **0.867 ± 0.040** | 0.449 ± 0.082 | 0.019 ± 0.007 |
| XGBoost (ReAct agent, 30 evaluations) | 0.444 ± 0.117 | 0.866 ± 0.039 | **0.453 ± 0.086** | 0.020 ± 0.009 |

The positive rate is 7.0%. Full tables: `report/table_results.md` and `results_agent/table_agent.md`.

**Tuning efficiency.** Best validation PR-AUC so far versus the number of evaluations, averaged over five splits
![Tuning curve](docs/fig_agent_curve.png)

| | Grid | Optuna | ReAct agent |
|---|---|---|---|
| Regret-AUC (lower is better) | 0.019 | 0.011 | 0.010 |

**Baseline figures:**

![PR-AUC, unseen circuits vs random split](report/fig_split_comparison.png)

![Precision-recall and ROC curves](report/fig_roc_pr.png)

More figures are in `report/`.

**Results**

- The learned models beat the gap heuristic on average, but logistic regression, grid search, Optuna and the agent are not discernable because their mean PR-AUC differs by 0.02 or less
- The agent ties with optuna and is about 0.01 ahead of grid search and better on 4 of 5 splits. Adds a one sentence rationale for every trial (`results_agent/agent_trace_seed*.log`); these are readable explanations, not verified.
- Most of the variance comes from which specific circuits are held out.
- XGBoost shows mild circuit memorization so it is suggestive but not conclusive with five splits.

## SHAP feature attributions

Shows which features the tuned XGBoost models rely on. It uses the saved checkpoints in `results_agent/ckpt`, only looks at the test circuits of each split, and needs no API key.

```bash
bash scripts/reproduce.sh shap
# or: python shap_analysis.py
```

Share of mean |SHAP| on test circuits, agent models (3 runs per split averaged), mean over the five splits:

| Feature | Share |
|---|---|
| gap_s | 0.28 |
| tyre_age_diff (attacker minus defender) | 0.13 |
| gap_m | 0.13 |
| speed_diff_kmh | 0.08 |
| att_tyre_age | 0.07 |
| drs_eligible | 0.07 |

![SHAP importance](results_shap/fig_shap_importance.png)

- The same three features are the top three in every split.
- The agent, Optuna and grid models rank the features almost the same (Spearman 0.95 to 0.99 within each split), so the tuners change the hyperparameters but not what the model relies on.
- A smaller gap, fresher attacker tyres compared to the defender and DRS eligibility push the predicted success up. `gap_s` and `gap_m` are closely related so the credit is split between them.
- SHAP explains the model, not what causes an overtake. For example older defender tyres lowering the score is probably mixed up with the stage of the race.

Files: `results_shap/shap_importance.csv`, `shap_agreement.csv`, `fig_shap_importance.png`, `fig_shap_beeswarm_seed0.png`.

## Leave-one-circuit-out

The five circuit splits are noisy (split-to-split sd of about 0.11), so this holds out each of the 24 circuits in turn. Of the other 23 circuits, four are used for validation (tuning and the F1 threshold) and 19 for training. Grid search and Optuna are tuned again inside every fold.

```bash
python loco.py run --shard 0 --nshards 1    # about 5 to 10 minutes, saves results_loco/fold_*.json
python loco.py report                       # table and figure
```

Mean PR-AUC over the 24 held-out circuits:

| Method | Mean | sd | Beats gap heuristic |
|---|---|---|---|
| Gap heuristic | 0.400 | 0.126 | n/a |
| Logistic regression | 0.496 | 0.178 | 21/24 |
| XGBoost (grid) | 0.503 | 0.173 | 20/24 |
| XGBoost (Optuna) | 0.511 | 0.165 | 21/24 |

![Leave-one-circuit-out](results_loco/fig_loco.png)

- Optuna is ahead of logistic regression by 0.015 ± 0.009 and of grid search by 0.008 ± 0.005 (standard errors over circuits), better on 15 of 24 circuits in both cases. That is within the noise.
- Optuna falls below the gap heuristic at three circuits: Monaco, Melbourne and Miami. PR-AUC goes up with the circuit's success rate (Spearman 0.62).
- The agent was not run again here (it would need about 700 Gemini calls). Its final configurations from the five splits are reused for the 19 circuits that were test circuits in a split, so they never saw that circuit. They are not tuned for each fold, so this is **not** a like-for-like comparison with Optuna: the agent configurations score 0.483 and Optuna 0.494 on the same 19 circuits. The fair agent comparison is the five-split table above.
- Per-circuit numbers use far fewer events than the split-level table, so they are not directly comparable to it.
- Optuna's search is random and can come out slightly differently on another machine or library version (a rerun gave 0.508 instead of 0.511).

Files: `results_loco/table_loco.md`, `loco_per_circuit_pr_auc.csv`, `fig_loco.png`, and one `fold_*.json` per circuit.

## Limitations and future work

Only green-flag events are included, the labels are automated, and there are five circuit splits rather than full leave-one-circuit-out. Labels are automated; a manual audit of 60 attempts (see [Label audit](#label-audit)) found about 83% precision on labelled successes.

## References and acknowledgments

This code builds on the following open-source work and ideas, and I thank their authors:

- FastF1 contributors (theOehrly). *FastF1*, https://github.com/theOehrly/Fast-F1 (race telemetry and timing data).
- Chen, T. and Guestrin, C. XGBoost: A Scalable Tree Boosting System. *KDD*, 2016.
- Akiba, T., Sano, S., Yanase, T., Ohta, T. and Koyama, M. Optuna: A Next-generation Hyperparameter Optimization Framework. *KDD*, 2019.
- Lundberg, S. M. and Lee, S.-I. A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems 30 (NeurIPS)*, 2017, pp. 4765-4774.
- Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K. and Cao, Y. ReAct: Synergizing Reasoning and Acting in Language Models. *ICLR*, 2023.
- Pedregosa, F. et al. Scikit-learn: Machine Learning in Python. *JMLR* 12, 2011.
- Tulabandhula, T. and Rudin, C. Tire Changes, Fresh Air, and Yellow Flags: Challenges in Predictive Analytics for Professional Racing. *Big Data* 2(2), 2014 (motivating prior work on race prediction).
- The tuning agent calls Google Gemini through the `google-genai` SDK.

F1 timing data is accessed through FastF1 and is used here for coursework.

## Label audit

`audit_sample.py` draws 60 attempts (30 labelled successes, 30 labelled failures, at most 3 per circuit and label, seed 0) and builds `audit/audit_sheet.csv` with official lap positions, pit flags and a watch list. 16 rows needed a manual check against race footage; the other 44 were confirmed only against lap data, so they are weaker evidence. Verdicts are in `audit/verdicts.txt`.

| Labelled | Correct | Rate | ~95% CI |
|---|---|---|---|
| Success | 25 / 30 | 0.83 | 0.70-0.97 |
| Failure | 29 / 30 | 0.97 | 0.90-1.00 |

- The five wrong successes (rows 21, 29, 33, 42, 43) were attempts where no lasting pass happened. Row 33 had a lapped defender, so the lapped-defender exclusion in the attempt definition does not catch every lapped car; a few such attempts may remain in the data.
- The one wrong failure (row 9) was a pass that held.
- The sample is balanced 30/30, not drawn at the 7% base rate, so these rates are not dataset-wide error rates. Because positives are rare, even a few percent of mislabelled failures could matter in absolute terms.
- Model comparisons use the same labels for every method. The audit does not show that the ranking of methods is unaffected by label noise; that was not tested.

Reproduce: `python audit_sample.py sample`, `context`, then fill `audit/verdicts.txt` and run `score`.
