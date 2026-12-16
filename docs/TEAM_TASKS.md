# Ownership and dependencies
| Member | Issue/task | Start now | Blocked until |
|---|---|---|---|
| 1 (lead) | EDA + preprocessing, later integration and GUI | Inspect dataset, freeze data contract | Final integration needs all models |
| 2 | CNN baseline | Conv1D design, dummy test | Real training needs Task 1 |
| 3 | LSTM baseline | LSTM design, dummy test | Real training needs Task 1 |
| 4 | Proposed CNN-LSTM | Design hybrid, agree config with 5 | Real training needs Task 1 |
| 5 | Improvement and comparison | Design tuning plan, comparison script | Real experiments need data and baseline config; comparison needs all results |

## First-day agreement
- Everyone reads data contract, uses same code conventions and installs dependencies.
- Member 4 shares a proposed baseline architecture/config early with Member 5; no need to wait for CNN/LSTM baselines.
- Member 1 publishes frozen split subject IDs, normalization artifacts, data checksum and instructions. Share actual arrays privately or regenerate locally.
- Members 2–5 can run shared dummy smoke checks, then train real models independently when inputs are ready.
- Member 5 compares validation results during tuning; test set is held for final evaluation after decisions are locked.
- Each model owner submits code, rationale, architecture diagram and standardized outputs. Member 1 integrates models into optional dashboard. Member 5 owns consolidated comparison, not GUI.
