# Raw milk transport — predictive models for the AAS-based architecture

Code accompanying the paper *Digitalization Architecture for Raw Milk Transport Based on the Asset Administration Shell Standard: A Proposal under the RAMI 4.0 Framework for Production Planning Decision-Making* (Iberoamerican Journal of Industrial Engineering).

The script reproduces the computational study in Section 5 of the paper:

- **Model A**: multiple linear regression of bacterial load, log(1+CFU/ml), from tank temperature, ambient temperature, time since milking and thermal integral.
- **Model B**: Random Forest classifier of milk quality (low/medium/high) from pH and temperature only, benchmarked against GBM, Decision Tree, KNN and SVM.
- **Integration function** `predict_milk_quality_from_aas()`: simulates the 15-minute AAS query cycle and returns quality class, class probabilities, bacterial estimate, quality category, alert level and recommendation.

These models are exploratory. They illustrate the AAS → model → MES data flow and do not constitute a validated industrial tool. See Section 6.2 of the paper for limitations.

## Requirements

Python 3.8 or later.

```
pip install -r requirements.txt
```

## Data

Neither dataset is redistributed here. Download them from the original sources and place them as follows:

```
modelo_predictivo_leche.py
data/
  milknew.csv                         <- Dataset B
  mendeley/                           <- Dataset A
    tank_temperature_probes/          (CSV files)
    laboratory_sample_analysis.csv
    weather_station.csv
    6_DoF_IMU/                        (optional)
```

| Dataset | Source | License |
|---|---|---|
| A. Bulk Milk Tank Performance (Cantarero Navarro et al., 2024) | https://data.mendeley.com/datasets/2sw758pw38/2 (DOI 10.17632/2sw758pw38.2) | CC BY 4.0 |
| B. Milk Quality Prediction (Shrijayan, 2022) | https://www.kaggle.com/datasets/cpluzshrijayan/milkquality | Not stated in the dataset documentation; check the Kaggle page before reuse |

If a dataset is not found, the script generates synthetic data with a similar structure so that it can still run. **The data source used by each model (real or synthetic) is printed on screen and shown in the figure titles.** Results obtained with synthetic data are for demonstration only.

## Running

```
python modelo_predictivo_leche.py
```

The script can also be run section by section in Spyder (cells marked `# %%`). It prints all metrics and saves `figure7_feasibility_panel.png` and `figure8_query_cycle.png` (Figures 7 and 8 of the paper) next to the script. All random seeds are fixed at 42.

## Reproducing the values reported in the paper

| Result in the paper | Data used |
|---|---|
| Table 4 (Model A) | Synthetic data generator, `generate_synthetic_mendeley(n_days=73, seed=42)` |
| Table 5 (Model B) | Real Dataset B (`milknew.csv`) |

With the synthetic generator, Model A gives R² = 0.729 on the 80/20 hold-out split, RMSE = 0.276 and five-fold cross-validated R² = 0.188 ± 0.921.

## Notes on the model formulation

- **Time since milking vs. time since loading.** Model A uses the time elapsed since milking, which includes on-farm storage. The AAS records only the time since loading into the cistern. The integration function therefore takes `hours_on_farm` and `hours_in_transport` separately and passes their sum to Model A. If `hours_on_farm` is not provided, it is set to 0 and a warning is returned.
- **Thermal integral.** When a temperature series is available (`temp_history`), cumulative exposure is computed as the sum of readings multiplied by the sampling interval, a discrete approximation of ∫T(t)dt. The product T × hours is used only when a single temperature value is available, which assumes constant temperature.
- **Real Dataset A.** The Mendeley files do not report the time since milking for each laboratory sample. In that case, Model A is fitted with temperature variables only, instead of assigning a constant value that would make the thermal integral collinear with temperature.
- **Extrapolation in Model B.** Dataset B covers temperatures of 34–90 °C. Queries at transport temperatures (4–12 °C) lie outside that range and are flagged as extrapolations.
- **Quality categories.** The A–E thresholds by CFU/ml follow the raw milk payment scale of the dairy company of the case study (name withheld) and are defined once in `QUALITY_THRESHOLDS`. They are commercial, not regulatory categories.

## Version history

- **2.0** — Revision for IJIE: relative paths, data-source reporting, no constant imputation of time since milking, thermal integral from temperature series, separation of on-farm and transport time, single set of quality thresholds, computed precision/recall in the summary figure, extrapolation warnings, compatibility with pandas 3.
- **1.0** — Version used for the original submission.

## License

[To be defined by the authors]
