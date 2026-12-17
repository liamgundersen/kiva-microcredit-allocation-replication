# Data dictionary

## `study_loans_processed.csv`

This is the final 300-loan analysis file used to construct the equal-budget portfolios.

- `loan_id`: anonymized sequential identifier that preserves the ordering of the original Kiva identifiers.
- `cohort`: monthly sample stratum.
- `status` and `actual_default`: historical outcome fields; expired loans have no observed repayment outcome.
- `loan_amount`: requested capital in U.S. dollars.
- `raw_final_impact_score`: weighted score formed from the four impact components.
- `impact_percentile`: within-sample rank of the raw impact score.
- `predicted_repayment_probability`: calibrated repayment-model prediction.
- `repayment_percentile`: within-sample rank of predicted repayment probability.
- `overall_score`: equal-weight average of impact and repayment percentiles.
- `funding_velocity_dollars_per_hour`: historical dollars funded divided by listing availability time.
- `allocation_lender_preference_velocity`: dollars assigned by the lender-preference portfolio.
- `allocation_model_50_50`: dollars assigned by the quantitative model.
- Impact-component, borrower-composition, country, climate, partner-history, sector, and historical-funding fields retain the definitions given in the paper and Appendix A.

Borrower names, narratives, original loan identifiers, precise coordinates, towns, and source-file paths were removed before publication.

## `impact_classifications.csv`

Frozen structured classifications returned by the impact-scoring system, together with rule-based component scores and the combined raw impact score. Free-text model explanations and evidence excerpts are excluded.

## `risk_validation_predictions.csv`

- `loan_id`: anonymized identifier within the full validation cohort.
- `posted_year`, `posted_month`: posting period.
- `target_default`: realized binary repayment outcome.
- `predicted_default_probability`: calibrated predicted probability of default.
- `predicted_repayment_probability`: one minus predicted default probability.
