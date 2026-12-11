# Value-at-Risk forecasting with GARCH, LSTM and hybrid models

Code for my MSc Data Science dissertation (University of Essex, 2026): a cross-asset comparison on the S&P 500, FTSE 100 and Bitcoin.

## Design

- **Data:** daily adjusted closing prices from Yahoo Finance, January 2010 to December 2024 (Bitcoin from September 2014), as log returns.
- **Models:** Student-t GARCH(1,1), LSTM and a hybrid GARCH-LSTM. All three are converted to VaR with the same Filtered Historical Simulation step.
- **Split:** chronological (training, network validation, tail calibration, 500 out-of-sample observations).
- **Evaluation:** one-day VaR at 95% and 99% (90% as robustness); exception counts, Kupiec, Christoffersen independence and conditional coverage, quantile loss, and Diebold-Mariano with Holm adjustment.

## Findings

No model is best overall.

- S&P 500: all three pass at 95%. At 99% the LSTM gives exactly the 5 expected exceptions and the lowest quantile loss, but its difference from GARCH is not significant after the Holm adjustment.
- GARCH is more robust on the FTSE 100 and on Bitcoin at 95%.
- At 99%, every FTSE 100 and Bitcoin specification overestimates risk and fails unconditional coverage.

Full results: [backtests](outputs/tables/backtest_results_90_95_99.csv) and [Diebold-Mariano tests](outputs/tables/diebold_mariano_results_90_95_99.csv).

## Limitations

- One random seed per network.
- No rolling re-estimation of parameters.
- Univariate scope; Expected Shortfall is not covered.

## Run it

```bash
conda env create -f environment.yml
conda activate tesis
jupyter lab
```

Run the notebooks in order:

1. `01_data_preparation.ipynb`: downloads the data, diagnostics and chronological split.
2. `02_model_training.ipynb`: GARCH, LSTM and hybrid models.
3. `03_backtesting.ipynb`: VaR backtests and model comparison.
4. `04_garch_specification_diagnostic.ipynb`: supporting comparison of GARCH specifications.

Data and trained models are not stored here; the notebooks recreate them. Results may differ slightly if Yahoo Finance revises its history or with other library versions.
