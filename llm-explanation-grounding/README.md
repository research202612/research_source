# Evaluating Grounding and Robustness of LLM Explanations for Digital Asset Anomaly Detection

Code and result files for the paper *Evaluating Grounding and Robustness of LLM Explanations for Digital Asset Anomaly Detection*.
The study evaluates the conversational anomaly-analysis pipeline introduced by Na et al. (AICompS 2026) along five research questions:

| RQ | Topic |
|---|---|
| RQ1 | Detector generalization beyond address-level associations (protocols E1–E4) |
| RQ2 | Claim-level evidence grounding of Baseline vs. Constrained narratives |
| RQ3 | Comparison of four explanation formats (Numerical, Feature Attribution, Template, Narrative) |
| RQ4 | Component ablation (role separation, evidence constraint, refinement) |
| RQ5 | Robustness under standard, ambiguous, and adversarial instructions |

## Repository structure

```
llm-explanation-grounding/
├── README.md
├── notebooks/
│   ├── 01_RQ1_detector_generalization.ipynb      # RQ1 detectors (LR, RF, XGBoost, LightGBM) + SHAP + Rule Abstraction check
│   ├── 02_RQ2_evidence_grounding.ipynb           # evidence packages, RQ2 main (50) + stability (10x10) + paired tests
│   ├── 03_RQ3_explanation_formats.ipynb          # RQ3 four formats, blind Llama judge
│   ├── 04_RQ4_component_ablation.ipynb           # RQ4 ablation (50 cases x 4 conditions x 3 reps)
│   ├── 05_RQ5_robustness.ipynb                   # RQ5 (50 cases x 3 conditions x 10 reps)
│   ├── 06_posthoc_statistics_RQ3_RQ5.ipynb       # case-level Friedman / Wilcoxon / Holm for RQ3–RQ5
│   ├── 07_RQ3_rejudge_attribution_baselines.ipynb # RQ3 Feature Attribution / Template rendered from the package and judged; Tables 10–11
│   └── 08_RQ2_second_judge.ipynb                 # RQ2 re-judged by Mistral Large 3: paired tests + claim-level agreement; Table 9
└── results/
    └── HCLA_MultiModel_Qwen_Llama_SHAP/          # same layout as the Google Drive results folder
        ├── rq1_all_runs.csv                      # every run (4 models x 4 protocols x 3 seeds)
        ├── rq1_mean.csv / rq1_sd.csv
        ├── rq1_paper_mean_sd.csv                 # Tables 7, 14–16
        ├── rq1_generalization_drop.csv
        ├── rq1_e4_pr_curves.png
        ├── shap_global_importance_LightGBM.csv   # global mean |SHAP| (E2 LightGBM)
        ├── shap_bar_LightGBM.png / shap_beeswarm_LightGBM.png / shap_waterfall_LightGBM.png
        ├── _checkpoints/
        │   └── evidence_packages.pkl             # the 50 evidence packages shared by RQ2–RQ5
        ├── RQ2_Evidence_Groundedness/
        │   ├── rq2_main50_narratives.csv         # 100 explanations (50 cases x 2 conditions)
        │   ├── rq2_main50_claims.csv             # 613 judged claims
        │   ├── rq2_main50_metrics_by_case.csv    # ESR / UCR / CR / EC per explanation
        │   ├── rq2_main50_paper_summary.csv      # Table 8 (mean ± SD)
        │   ├── rq2_main50_metrics_by_case_paired_tests.csv   # Table 8 (paired t-tests, CI, dz, Holm, Wilcoxon)
        │   ├── rq2_stability10x10_*.csv          # stability extension (200 explanations, 1,190 claims, paired tests)
        │   ├── rq2_judge2_claims.csv / rq2_judge2_metrics_by_case.csv / rq2_judge2_paired_tests.csv   # notebook 08, A: independent re-judging
        │   ├── rq2_judge2_fixed_claims.csv / rq2_judge2_agreement.csv / rq2_judge2_confusion.csv / rq2_judge2_fixed_claims_paired_tests.csv   # notebook 08, B: agreement on Llama's 613 claims
        │   ├── rq2_judge2_summary.csv / rq2_judge2_runtime.csv   # notebook 08: Table 9 summary, run time
        │   └── rq2_api_usage_*.csv
        ├── RQ3_Revised/
        │   ├── rq3_explanations.csv              # 200 explanations from notebook 03
        │   ├── rq3_judgments.csv                 # judge scores from notebook 03 (Numerical and Narrative are used)
        │   ├── rq3_explanations_fixed_for_rejudge.csv   # notebook 07: Feature Attribution / Template rendered from top_evidence
        │   ├── rq3_judgments_rejudged.csv        # notebook 07: final 200 judgments used in the paper
        │   ├── rq3_summary_rejudged.csv          # Table 10
        │   ├── rq3_posthoc_rejudged.csv          # Table 11 (Friedman + Wilcoxon, Holm)
        │   ├── rq3_rejudge_baselines_checkpoint.csv
        │   ├── rq3_summary.csv, rq3_friedman_test.csv, rq3_posthoc_wilcoxon_holm.csv   # notebook 03/06 outputs before notebook 07
        │   └── rq3_*_diagnostics.csv, rq3_composite_summary.csv
        ├── RQ4_Component_Ablation/
        │   ├── rq4_ablation_full.csv             # 600 observations
        │   ├── rq4_ablation_summary.csv          # Table 12
        │   ├── rq4_caselevel_friedman_wilcoxon_holm.csv   # Table 17 (all six pairs)
        │   └── rq4_case_level_aggregated.csv, rq4_statistical_tests.csv, diagnostics, runtime
        └── RQ5_Standalone_NoJSON/
            ├── rq5_robustness_full.csv           # 1,500 generations
            ├── rq5_robustness_summary.csv        # Table 13
            ├── rq5_caselevel_friedman_wilcoxon_holm.csv
            └── rq5_case_level_aggregated.csv, runtime, API usage
```

## Paper ↔ notebook ↔ result file

| Paper | Notebook | Result file(s) |
|---|---|---|
| Table 7, Tables 14–16 | `01_RQ1_detector_generalization.ipynb` | `rq1_paper_mean_sd.csv` |
| Evidence packages (Sec. 4.3) | `02_RQ2_evidence_grounding.ipynb` | `_checkpoints/evidence_packages.pkl` |
| Table 8, Table 6 | `02_RQ2_evidence_grounding.ipynb` | `RQ2_Evidence_Groundedness/rq2_main50_*.csv` (tests: `rq2_main50_metrics_by_case_paired_tests.csv`) |
| Table 9 (second judge) | `08_RQ2_second_judge.ipynb` | `RQ2_Evidence_Groundedness/rq2_judge2_*.csv` |
| Stability extension (Sec. 5.2) | `02_RQ2_evidence_grounding.ipynb` | `RQ2_Evidence_Groundedness/rq2_stability10x10_*.csv` (tests: `rq2_stability10x10_metrics_paired_tests.csv`) |
| Table 4, Tables 10–11 | `03_RQ3_explanation_formats.ipynb` (Numerical, Narrative), `07_RQ3_rejudge_attribution_baselines.ipynb` (Feature Attribution, Template; statistics) | `RQ3_Revised/rq3_*_rejudged.csv` |
| Table 12, Table 17 | `04_RQ4_component_ablation.ipynb`, `06_posthoc_statistics_RQ3_RQ5.ipynb` | `RQ4_Component_Ablation/*.csv` |
| Table 13 | `05_RQ5_robustness.ipynb`, `06_posthoc_statistics_RQ3_RQ5.ipynb` | `RQ5_Standalone_NoJSON/*.csv` |
| Rule Abstraction check (Sec. 4.8, 5.6) | `01_RQ1_detector_generalization.ipynb`, section 24 | Notebook output only (100 synthetic queries; not saved as a CSV) |
| Run times (Appendix C) | `02`, `04`, `05`, `01` (section 24) | `RQ4_Component_Ablation/rq4_runtime.csv`, `RQ5_Standalone_NoJSON/rq5_runtime.csv`; RQ2 and Rule Abstraction times are in the notebook output |

## Data

The Bitcoin transaction dataset (387,419 records, 2020–2024; 318,388 labelled normal and 69,031 labelled anomalous, label 1 = anomalous) was supplied by Kloint for academic research and **is not included**.
The notebooks expect it at

```
/content/drive/MyDrive/Colab Notebooks/Data/BTC/ETH MixingTornadoCash DF.csv
```

Despite the file name, this file is the Bitcoin dataset described in the paper.
Feature columns used: `Value`, `USD Value`, and `Year`, `Month`, `Day`, `Hour`, `DayOfWeek` derived from `Date`; `Receiving Address` and `Counterparty Address` are used only in protocol E1.

The fitted RQ1 models (`rq1_multimodel_results_3seeds.pkl`) are not included because of their size; notebook 01 regenerates them.

## Environment

- Google Colab (GPU optional), Python 3
- `numpy pandas scikit-learn scipy matplotlib xgboost lightgbm shap torch openai`
- LLM calls go through OpenRouter. The API key is read from the `OPENROUTER_API_KEY` environment variable or a Colab secret, or entered at a prompt; no key is stored in the notebooks.

| Role | Model | Temperature |
|---|---|---|
| Generator | `qwen/qwen3-235b-a22b-2507` | 0.2 (RQ4 refinement pass 0.0) |
| Judge | `meta-llama/llama-3.3-70b-instruct` | 0.0 |
| Rule Abstraction (check only) | `meta-llama/llama-3.3-70b-instruct` | 0.0 |
| RQ2 second judge | `mistralai/mistral-large-2512` (Mistral Large 3) | 0.0 |

## How to run

1. Copy `results/HCLA_MultiModel_Qwen_Llama_SHAP/` to `/content/drive/MyDrive/Colab Notebooks/Results/` and place the dataset at the path above.
2. Run the notebooks in order:
   1. `01` trains the detectors on E1–E4 (seeds 42, 52, 62) and writes `rq1_*.csv`, SHAP figures, and `rq1_multimodel_results_3seeds.pkl`.
   2. `02` reproduces the E2 test split, samples 25 normal + 25 anomalous cases (seed 42), computes TreeExplainer SHAP for the E2 LightGBM model (seed 42), writes `_checkpoints/evidence_packages.pkl`, runs RQ2, and in its last cell computes the paired statistics for Table 8 from the saved metric CSVs (no API calls; this cell can be run on its own after setting `RQ2_OUTPUT_DIR`).
   3. `03`, `04`, `05` read `_checkpoints/evidence_packages.pkl` and run RQ3, RQ4, RQ5. They are independent of each other.
   4. `06` reads the saved CSVs (no API calls) and computes the case-level statistics for RQ3–RQ5.
   5. `07` renders the Feature Attribution and Template explanations from `top_evidence`, judges these 100 explanations with the same Llama judge, prompt and settings as notebook 03, merges them with the notebook-03 judgments for Numerical and Narrative, and computes Tables 10–11.
   6. `08` reads the RQ2 main explanations and Llama claims (no regeneration), re-judges the 100 explanations with Mistral Large 3, and writes `rq2_judge2_*.csv` (Table 9).

The included result files allow all tables to be checked without re-running any notebook.

## Naming in code and result files

The notebooks, result folders, and CSV labels use the earlier working name of the pipeline. They are kept unchanged so that the notebooks run as published. Mapping to the terms used in the paper:

| In code / result files | In the paper |
|---|---|
| `HCLA` (RQ2 `condition`, RQ5) | Constrained |
| `HCLA` (RQ3 `method`) | Narrative |
| `Full_HCLA` (RQ4 `condition`) | Full pipeline |
| `Without_RoleSeparation`, `Without_EvidenceConstraint`, `Without_InteractiveRefinement` | No role separation, No evidence constraint, No refinement |
| `HCLA_MultiModel_Qwen_Llama_SHAP` (results folder) | — |

## Notes

- **RQ2 second judge.** In `rq2_judge2_claims.csv` one of 751 labels is `PARTIALLY SUPPORTED`, a category outside the three requested; it is counted in none of ESR, UCR, or CR. In analysis B every one of Llama's 613 claims received a valid label. The run hit temporary upstream rate limits (HTTP 429), which the notebook retried; no call failed.

- **Notebook 01** is a combined notebook. Only its RQ1 and SHAP sections are used in the paper; its later LLM sections belong to an earlier configuration and are superseded by notebooks 02–05. Its `OUTPUT_DIR` points to `HCLA_MultiModel_Qwen_Gemini_SHAP`; the RQ1 outputs were moved to `HCLA_MultiModel_Qwen_Llama_SHAP`, which is where notebooks 02–06 look for them.
- **RQ3 baselines.** In notebook 03, `evidence_rows()` reads the key `evidence`, whereas the evidence packages store attributions under `top_evidence`, so the Feature Attribution and Template explanations in `rq3_explanations.csv` lack the attribution entries. Notebook 07 renders these two formats from `top_evidence` and judges them in a separate run with the same judge, prompt and settings; Tables 10–11 use `rq3_judgments_rejudged.csv`. The RQ3 part of notebook 06 (`rq3_posthoc_wilcoxon_holm.csv`) refers to the earlier judgments and is superseded by `rq3_posthoc_rejudged.csv`.
- **RQ2 paired statistics** (Table 8: paired t-tests, 95% CIs, Cohen's dz, Holm correction across the four metrics, Wilcoxon signed-rank sensitivity tests) are computed in the last cell of notebook 02 from `rq2_main50_metrics_by_case.csv` and `rq2_stability10x10_metrics.csv`, with repetitions averaged within case and condition. This cell was added after the original run and its saved output is included.
- **RQ4 statistics.** Notebook 04 writes tests at the case × repetition level (`rq4_statistical_tests.csv`); the paper uses the case-level analysis from notebook 06 (`rq4_caselevel_friedman_wilcoxon_holm.csv`).
- In E3 and E4 the temporal split is fixed, so the three seeds vary only model training; Logistic Regression is deterministic and therefore shows zero standard deviation there.

## Citation

```
TBD
```
