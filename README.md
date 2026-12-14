# Earthquake hypocentre depth in the broader Croatian Adriatic–Dinarides region

Code, data and results for the paper "Regression and Neural Network Modelling of Earthquake Hypocentre Depth in the Adriatic Carbonate Platform and Its Margin towards the Apulian Carbonate Platform" by Toni Čvrljak, Tomislav Malvić and Uroš Barudžija (University of Zagreb, Faculty of Mining, Geology and Petroleum Engineering).

Hypocentre depth is predicted from epicentre coordinates, magnitude, year and month (encoded as sine and cosine) with four models: a mean baseline (DR), linear regression (LR), an RBF neural network (RBFNN) and a multilayer perceptron (MLP). The models are compared with random and spatial block (1° × 1°) five-fold cross-validation, each repeated five times. More details are in the paper.

## Data

`data/earthquakes_2000_2025.csv` contains 6,197 earthquakes from the USGS catalogue (https://earthquake.usgs.gov/fdsnws/event/1/): 2000–2025, magnitude 2.0 and above, 40–47° N and 12–20° E.

`naturalearth/` contains the 1:50m coastline and country borders from Natural Earth (https://www.naturalearthdata.com/), used for the map in Figure 5. If the files are missing, the script downloads them.

## How to run

We used Python 3.12.16. From the repository root:

```
python -m pip install -r requirements.txt
python src/data_figures.py
python src/hypocentre_depth_regression.py
```

Depending on the hardware, the first script runs in a few seconds and the second in a few minutes. Tables are saved to `results/` and figures to `figures/` (PNG at 600 dpi and PDF). For reproducibility, use the package versions specified in `requirements.txt`. Results may vary slightly with other versions.

To reproduce the sensitivity analysis in Appendix A, change `BLOCK_DEG` in `src/hypocentre_depth_regression.py` to 0.5, 0.75, 1.25 or 1.5 and run the script separately for each block size, keeping all other settings unchanged. The numerical results and p-values are saved in `results/tables_2_3.csv` and `results/ttest_corrected.csv`, respectively. Each run overwrites the regression output files in `results/` and `figures/`, so save the results before changing the block size. Restore `BLOCK_DEG = 1.0` and run the script again to reproduce the main analysis.

## Output

| File | In the paper |
|---|---|
| `results/table_1.csv` | Table 1 |
| `figures/fig3_depth_histogram.png` | Figure 3 |
| `figures/fig4_epicentre_map.png` | Figure 4 |
| `results/tables_2_3.csv` | Tables 2 and 3 |
| `results/ttest_corrected.csv` | p-values in the text (corrected resampled t-test, Nadeau and Bengio 2003) |
| `figures/fig5_mlp_mae_per_block.png` | Figure 5 |
| `results/results_per_fold.csv` | errors for every test fold |
| `results/results_summary.csv` | means and standard deviations over all folds |
| `results/mlp_mae_per_block.csv` | MLP error per 1° block, used for Figure 5 |

## License

The code is released under the MIT License (see `LICENSE`). The earthquake data are sourced from the USGS catalogue. Natural Earth data are in the public domain.

## Contact

Toni Čvrljak, toni.cvrljak@rgn.unizg.hr
