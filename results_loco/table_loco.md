| Method | Mean PR-AUC over circuits | sd | Median | Circuits beating gap heuristic |
|---|---|---|---|---|
| Gap heuristic | 0.400 | 0.126 | 0.365 | 0/24 |
| Logistic regression | 0.496 | 0.178 | 0.465 | 21/24 |
| XGBoost (grid) | 0.503 | 0.173 | 0.468 | 20/24 |
| XGBoost (Optuna) | 0.511 | 0.165 | 0.502 | 21/24 |

Agent comparison on the 19 circuits that were test circuits in at least one split:

| Method | Mean PR-AUC |
|---|---|
| Gap heuristic | 0.381 |
| Logistic regression | 0.477 |
| XGBoost (grid) | 0.485 |
| XGBoost (Optuna) | 0.494 |
| ReAct agent (transferred configs) | 0.483 |

Agent minus Optuna (same circuits): -0.011 ± 0.004 (s.e.), agent better on 4/19
XGBoost (Optuna) minus Logistic regression (all 24 circuits): +0.015 ± 0.009 (s.e.), better on 15/24
XGBoost (Optuna) minus XGBoost (grid) (all 24 circuits): +0.008 ± 0.005 (s.e.), better on 15/24
Spearman(circuit positive rate, Optuna PR-AUC) = 0.62
