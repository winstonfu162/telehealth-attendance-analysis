# Telehealth, Missed Visits, and Modeled Clinic Revenue in U.S. Primary Care

**Abhiram Yerramsetti and Winston Fu**

This research supplement reproduces the meta-analysis and clinic decision model. The financial results are projections under specified payment, attendance and staffing assumptions. They do not measure realized clinic revenue.

## Reproduce the results

Use Python 3.12 in a fresh virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python analysis.py results
python figures.py results
```

The first script writes CSV tables and checks 69 fixed numerical targets. The second checks the identifier audit against the screening log and writes three PDFs to the same directory.

## Files

- `supplementary_workbook.xlsx` contains the screening decisions, study estimates, identifier checks, model inputs and calculations. Start with the **Read me** worksheet.
- `analysis.py` contains the study estimates and model assumptions used for the calculations. Editing workbook scenarios does not change these Python inputs.
- `figures.py` creates the screening flow diagram, forest plot and financial figure. Keep the workbook and scripts together.
- `requirements.txt` lists the tested package versions.

## Scope and limitations

The scripts reproduce calculations from aggregate inputs. They do not rerun the literature searches. The second author independently verified the eight studies in the main meta-analysis. The broader review has not been independently verified. Record 1146 remains outside the synthesis because the clinic locations could not be confirmed. The workbook documents the remaining identifier uncertainty.

## Review process

Abhiram Yerramsetti and Winston Fu jointly designed the study, searched and screened the literature, extracted and appraised the evidence, developed the code, analyzed the data, prepared the figures and tables, and drafted and revised the manuscript. Searches, screening and full-text review took place on December 25, 2026. Both authors independently completed the ROBINS-I signaling questions for the eight main studies and reconciled their judgments, confirming all seven domains and overall ratings. The other 12 assessments in **Bias domains** remain provisional. No protocol was prepared. The original query-specific date limits could not be recovered.

The main analysis includes eight studies. Four count-based comparisons (S08, S09, S111 and S113) and one mixed-clinic comparison (S125) were excluded from all syntheses for critical risk of bias. Their inputs remain available for audit. Table IV and the forest plot add four eligible count-based comparisons, three mixed-clinic comparisons or both to the main pool. These analyses use overlapping sets of studies.

The Ojinnaka 2025 abstract reports an odds ratio of 0.41 without confirming adjustment. The pooled estimate excluding it is 0.79 (95% CI 0.50–1.25). Figure 3 rounds percentages to whole numbers. The no-parity scenario showed a gain in 1,333 of 200,000 draws and the below-full-Medicaid-rate scenario in none.

## License

The [MIT License](LICENSE) applies only to `analysis.py` and `figures.py`. It does not cover the workbook, manuscript, data, figures or third-party materials.
