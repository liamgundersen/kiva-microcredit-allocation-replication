# Can Machine-Learning Models Improve Microcredit Allocation?

Replication materials for **“Can Machine-Learning Models Improve Microcredit Allocation? A Comparison of Historical Lender-Preference and Model Portfolios.”**

The study compares a historical Kiva lender-preference portfolio with a quantitative allocation model. Both strategies select from the same stratified sample of 300 Kiva loan opportunities from July–September 2013 and receive the same $100,000 budget.

## Repository contents

- `code/` contains the impact-scoring, repayment-model, portfolio-allocation, bootstrap, and portfolio-characteristics scripts.
- `data/processed/study_loans_processed.csv` contains the anonymized 300-loan analysis file and the frozen scores used in the paper.
- `data/processed/impact_classifications.csv` contains the frozen structured impact classifications and component scores.
- `data/processed/risk_validation_predictions.csv` contains anonymized out-of-time predictions and outcomes for the complete Q3 2013 validation cohort.
- `models/` contains the frozen calibrated repayment model.
- `results/` contains the reported portfolio comparisons and bootstrap outputs.

Borrower names, narratives, original Kiva loan identifiers, and precise locations are excluded. The replacement `loan_id` preserves the ordering of the original identifiers so that deterministic tie-breaking produces the reported portfolios.

## Reproduce the primary allocation results

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

mkdir -p replication_run
cp data/processed/study_loans_processed.csv \
  replication_run/kiva_study_300_overall_scores_repaired.csv
cd replication_run

python ../code/run_100k_preference_study.py
python ../code/bootstrap_kiva_100k.py \
  --input kiva_100k_loan_allocations.csv \
  --resamples 10000 --seed 42
python ../code/analyze_kiva_100k_characteristics.py \
  --input kiva_100k_loan_allocations.csv \
  --resamples 10000 --seed 42
python ../code/bootstrap_kiva_need_sector_expired.py \
  --input kiva_100k_loan_allocations.csv \
  --resamples 10000 --seed 42
```

The primary allocation script has been checked against the archived output in `results/`; all numeric values reproduce exactly.

## Repayment model

`code/train_score_kiva_study_300.py` documents the chronological training and calibration procedure. The frozen fitted model is provided in `models/`, and the full validation cohort’s anonymized predictions and realized outcomes are provided in `data/processed/risk_validation_predictions.csv`. These predictions reproduce the reported ROC-AUC, precision-recall AUC, Brier score, calibration, and monthly validation results without releasing borrower-level identifying fields.

## Impact score

`code/final_score_research_2013_q3.py` and its component modules document the impact-classification procedure. Re-running the language-model calls requires an OpenAI API key and the historical World Bank subnational poverty files described in the paper. To avoid nondeterminism and unnecessary API use, `data/processed/impact_classifications.csv` provides the frozen structured classifications and scores used in the reported analysis.

## Source data

The source records and external indicators were obtained from:

- [Kiva Data Snapshots](https://www.kiva.org/build/data-snapshots)
- [World Development Indicators](https://databank.worldbank.org/source/world-development-indicators)
- [Worldwide Governance Indicators](https://www.worldbank.org/en/publication/worldwide-governance-indicators)
- [World Bank Subnational Poverty and Inequality Database](https://datacatalog.worldbank.org/search/dataset/0062075/subnational-poverty-and-inequality-database)
- [TerraClimate](https://www.climatologylab.org/terraclimate.html)

Users should consult and comply with the original providers’ terms when obtaining source data.

## Citation

Please cite the accompanying paper. Citation metadata are also provided in `CITATION.cff`.

## License

The analysis code is released under the MIT License. The processed data remain subject to the terms of their original data providers; see `LICENSE`.
