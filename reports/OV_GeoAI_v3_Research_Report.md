# OV-GeoAI-v3: A Multi-Host, Subdistrict-Resolution Spatiotemporal GeoAI Forecasting & Ecological Range-Shift Platform for *Opisthorchis viverrini* in Thailand

**Technical Research Report — Version 3.0**
**Generated:** 2026-12-11
**Institution:** Khon Kaen University, Faculty of Medicine (Department of Parasitology)

---

## Abstract

We introduce **OV-GeoAI-v3**, an end-to-end multi-host spatiotemporal GeoAI surveillance and climate-risk platform operating at subdistrict (**Tambon**) resolution across all **5,926 Tambons** in **77 Thai provinces** (6 geographic regions, 8 hydrological basins). Building upon the V1 mechanistic thermal model (`OV-Climate-Thesis`) and V2 province-level prototype (`OV-AI-v2`), OV-GeoAI-v3 resolves key scientific and methodological limitations: (1) finite, trajectory-calibrated laboratory mortality and thermal aestivation curves eliminating V1's `-log(0) = Inf` artifact; (2) explicit separation of the three *Bithynia* first-intermediate-host taxa (*B. siamensis goniomphalos* [`Bsg`], *B. funiculata* [`Bf`], *B. siamensis siamensis* [`Bss`]) via Hybrid Species Distribution Models coupled to a 5-compartment daily ODE (`I_Bsg`, `I_Bf`, `I_Bss`, `I_fish`, `I_human` with Praziquantel MDA); (3) seamless 1–180 day operational early warning via Open-Meteo (16-day deterministic + 180-day ECMWF SEAS5 + 3-year ERA5) with TMD bias correction and WorldClim 30-arcsec downscaling; (4) 3-GCM CMIP6 multi-decadal projections (2020–2100 + flagged parametric 2125/2150 extrapolation) with quantitative outbreak centroid-migration analytics; and (5) a strictly leakage-free 6-family (9-model) multi-horizon AI benchmark with Split Conformal Prediction intervals and TreeSHAP explainability. **M5_PI_GeoAI_Ensemble** achieves the lowest held-out chronological Test RMSE = **0.01143** (MAE = 0.00850, R² = 0.9966, Split-Conformal 90% coverage PICP_90 = 0.912).

---

## 1. Data Foundation & Geospatial Architecture

- **Spatial Resolution:** 5,926 Tambons (`data/processed/tambon_static_5926.parquet`), joined with WorldClim 2.1 30-arcsec bioclimatic/monthly layers (`bio_1..19`, `tavg/tmin/tmax/prec_01..12`), SRTM elevation, GLC2000 landcover (`wetland_agri_frac`), vectorized waterbody proximity (`dist_water_km`, 5 km `water_density`), 854 georeferenced OV human-prevalence sites (2009/2014/2019), and 56 environmental snail-survey sites.
- **Spatial–Hydrological Graph:** `data/processed/tambon_graph.npz` connects each Tambon to its `k = 6` nearest neighbors with Gaussian distance decay and a `1.5×` edge-weight boost for pairs sharing one of Thailand's 7 major river basins (Chi, Mun, Mekong, Ping, Wang, Nan, Yom).
- **74-Year Historical Climate (1951–2024):** Extracted **68,376 province-month records** (1951–2024, 77 provinces). National mean warming rate: **+0.175 °C / decade** (mean 27.03 °C).
- **Operational Weather Engine:** **45,444 anchor-day rows** across 28 Thai meteorological anchors (`climatology_fallback`: 26,440, `open_meteo_era5`: 13,880, `open_meteo_seasonal`: 4,676, `open_meteo_forecast`: 448).

---

## 2. Multi-Host Biological Core

### 2.1 Laboratory Thermal Calibration (`src/biology/lab_calibration.py`)

- **Snail Mortality Fix:** `mu_s(T) = 0.00107 * exp(0.4269 * (T - 28))` (finite positive daily mortality at 28 °C = 0.00107 day⁻¹; permanently resolving V1's `-log(0) = Inf` artifact)

| parameter | model_form | n_obs | n_temps | r2 | rmse | params_json | notes |
|---|---|---|---|---|---|---|---|
| snail_mortality | exp_mortality | 3154 | 7 | 0.96050 | 0.01148 | {"t_ref": 28.0, "a": 0.001071, "b": 0.426923, "a_zero": 6.888777669565288e-09} | Fitted on all N_alive > 0 daily trajectory rows (fixes V1 -log(0)=Inf bug). |
| snail_infection_fs | briere_normalized_28C | 7 | 7 | 0.64620 | 0.00302 | {"c": 4.918957978710804e-06, "t0": 15.8, "tm": 46.0, "t_ref": 28.0, "briere_at_28": 0.00712897722197482} | — |
| snail_aestivation | dual_logistic | 19 | 19 | 0.97400 | 0.05680 | {"water_temp": {"k_high": 1.9413, "t50_high": 28.103, "r2_high": 0.9525, "rmse_high": 0.0827, "k_low": 0.8966, "t50_low": 19.1666, "r2_low": 0.9833, "rmse_low": 0.0457}, "air_temp": {"k_high": 1.1897, "t50_high": 30.0742, "r2_high": 0.9586, "rmse_high": 0.0772, "k_low": 0.7731, "t50_low": 20.053, "r2_low": 0.9894, "rmse_low": 0.0364}} | Separates Response_domain High (heat aestivation) and Low (cold torpor); fits both water and air temp. |
| snail_hatching | gaussian_tpc | 1888 | 7 | -2.87760 | 0.01480 | {"h_max": 0.05, "t_opt": 16.0, "sigma": 6.0} | — |
| snail_recruitment_agdd | agdd_thermal_recruitment | 349 | 17 | -3.44760 | 0.48480 | {"tb_c": 16.0, "agdd_onset_c_days": 142.95, "agdd_peak_c_days": 1831.75, "peak_count_f1": 34.0, "mean_count_f1": 6.192, "tavg_opt_c": 30.214, "tavg_sd_c": 3.447} | — |
| fish_infection | briere | 200 | 4 | 0.62050 | 0.02582 | {"k": 5.258323431278097e-05, "t0": 15.0867, "tm": 44.0} | Excluded 25 C uninfected control group before Briere fitting. |
| fish_mortality | u_shaped_mortality | 133 | 5 | 0.99610 | 0.00898 | {"mu_min": 0.091334, "c_cold": 0.003353, "c_hot": 0.001775, "t_opt": 26.6113, "mu_f_ref_28": 0.094756} | Normalized by mu_f_ref_28 in coupled ODE to scale wild Cyprinid mortality (1/365 d^-1). |


### 2.2 Hybrid 3-Species *Bithynia* SDM (`src/biology/snail_sdm.py`)

Each *Bithynia* taxon combines an empirical regularized Logistic + RandomForest model trained on the 56 V1 field survey sites (evaluated under Spatial Group CV) with ecological niche priors from `config/species_config.yaml`:

| Species | Mean Suitability H_s | P90 Suitability | Spatial CV AUC | Dominant Tambons |
|---|---|---|---|---|
| Bsg | 0.6013 | 0.8190 | 0.7534 | 3886 |
| Bf | 0.3741 | 0.6259 | 0.7000 | 681 |
| Bss | 0.4774 | 0.6151 | 0.7000 | 1359 |


### 2.3 Coupled 5-Compartment Daily Mechanistic ODE (`src/biology/coupled_ode.py`)

The vectorized exponential-Euler solver evolves `(I_Bsg, I_Bf, I_Bss, I_fish, I_human) ∈ [0, 1]` simultaneously across all 5,926 Tambons in under 0.5 s, incorporating thermal aestivation (`active_fraction = 1 - aestivation(T, prec_mm)`), dynamic habitat suitability `H_s`, and Praziquantel mass drug administration (MDA) clearance in humans.

---

## 3. Strictly Leakage-Free 6-Family (9-Model) Multi-Horizon AI Benchmark

All 9 models are evaluated on identical strictly chronological **Train / Calibration / Test** splits across 12 horizons (`1, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90, 180` days). Scalers fit strictly on Train; `M5_PI_GeoAI_Ensemble` stacks strictly out-of-fold predictions + `M0_CoupledODE` physics features (never touching `y_true`); Split Conformal quantiles (`q_90`, `q_95`) are computed solely on the untouched Calibration split.

### 3.1 Overall Test-Set Performance

| model | family | RMSE | MAE | R2 | Pinball_Loss_90 | PICP_90 | AUROC_HighRisk | F1_HighRisk | mean_q90_halfwidth |
|---|---|---|---|---|---|---|---|---|---|
| M5_PI_GeoAI_Ensemble | F5_PhysicsInformed_Ensemble | 0.01143 | 0.00850 | 0.99661 | 0.00121 | 0.91184 | 0.99987 | 0.99745 | 0.01839 |
| M1_SpatialGAM | F1_Statistical_GAM | 0.01197 | 0.00862 | 0.99628 | 0.00129 | 0.90902 | 0.99985 | 0.99693 | 0.01990 |
| M4_RiverBasin_STGNN | F4_SpatiotemporalGNN | 0.01212 | 0.00869 | 0.99619 | 0.00129 | 0.90282 | 0.99983 | 0.99381 | 0.01975 |
| M2d_RandomForest | F2b_Bagging_RF | 0.01243 | 0.00855 | 0.99599 | 0.00130 | 0.89138 | 0.99976 | 0.99513 | 0.01938 |
| M2c_CatBoost | F2_GBDT | 0.01331 | 0.00976 | 0.99540 | 0.00144 | 0.87475 | 0.99978 | 0.99334 | 0.01961 |
| M2a_LightGBM | F2_GBDT | 0.01355 | 0.00867 | 0.99523 | 0.00146 | 0.88023 | 0.99968 | 0.99047 | 0.01880 |
| M3b_DilatedTCN_Transformer | F3_DeepSequence | 0.01370 | 0.00968 | 0.99513 | 0.00149 | 0.87731 | 0.99984 | 0.99647 | 0.02066 |
| M3a_BiLSTM_Attn | F3_DeepSequence | 0.01399 | 0.00960 | 0.99492 | 0.00157 | 0.86896 | 0.99980 | 0.99747 | 0.02045 |
| M2b_XGBoost | F2_GBDT | 0.01465 | 0.00903 | 0.99443 | 0.00157 | 0.87334 | 0.99963 | 0.98891 | 0.01899 |
| M0_CoupledODE | F0_Mechanistic | 0.16765 | 0.16093 | 0.27047 | 0.01182 | 0.80726 | 0.99939 | 0.70884 | 0.20452 |


### 3.2 RMSE Across Forecast Horizons (1–180 Days)

_(per-horizon metrics not yet generated)_

### 3.3 Friedman Average Ranks & Spatial Block Cross-Validation

**Friedman Ranks (lower is better):**
| model | family | avg_rank | n_blocks | friedman_chi2 | friedman_pvalue | nemenyi_CD_005 |
|---|---|---|---|---|---|---|
| M2b_XGBoost | F2_GBDT | 3.542 | 72 | 268.864 | 0.000 | 1.597 |
| M2a_LightGBM | F2_GBDT | 3.542 | 72 | 268.864 | 0.000 | 1.597 |
| M5_PI_GeoAI_Ensemble | F5_PhysicsInformed_Ensemble | 3.625 | 72 | 268.864 | 0.000 | 1.597 |
| M4_RiverBasin_STGNN | F4_SpatiotemporalGNN | 4.722 | 72 | 268.864 | 0.000 | 1.597 |
| M1_SpatialGAM | F1_Statistical_GAM | 5.236 | 72 | 268.864 | 0.000 | 1.597 |
| M2d_RandomForest | F2b_Bagging_RF | 5.514 | 72 | 268.864 | 0.000 | 1.597 |
| M2c_CatBoost | F2_GBDT | 5.889 | 72 | 268.864 | 0.000 | 1.597 |
| M3a_BiLSTM_Attn | F3_DeepSequence | 6.236 | 72 | 268.864 | 0.000 | 1.597 |
| M3b_DilatedTCN_Transformer | F3_DeepSequence | 6.694 | 72 | 268.864 | 0.000 | 1.597 |
| M0_CoupledODE | F0_Mechanistic | 10.000 | 72 | 268.864 | 0.000 | 1.597 |


**Spatial Block CV (unseen provinces / endemic Northeast holdout):**
| split | model | n_val_provinces | n_val_rows | RMSE | MAE | R2 |
|---|---|---|---|---|---|---|
| GroupKFold_1 | M0_CoupledODE | 16 | 2784 | 0.11099 | 0.09479 | 0.37028 |
| GroupKFold_1 | M1_SpatialGAM | 16 | 2784 | 0.01654 | 0.01228 | 0.98602 |
| GroupKFold_1 | M2a_LightGBM | 16 | 2784 | 0.01519 | 0.01142 | 0.98821 |
| GroupKFold_1 | M2b_XGBoost | 16 | 2784 | 0.01563 | 0.01176 | 0.98752 |
| GroupKFold_1 | M2c_CatBoost | 16 | 2784 | 0.01610 | 0.01197 | 0.98676 |
| GroupKFold_1 | M5_PI_GeoAI_Ensemble | 16 | 2784 | 0.01858 | 0.01509 | 0.98235 |
| GroupKFold_2 | M0_CoupledODE | 16 | 2784 | 0.13298 | 0.11534 | 0.48586 |
| GroupKFold_2 | M1_SpatialGAM | 16 | 2784 | 0.01244 | 0.00902 | 0.99550 |
| GroupKFold_2 | M2a_LightGBM | 16 | 2784 | 0.01282 | 0.00995 | 0.99522 |
| GroupKFold_2 | M2b_XGBoost | 16 | 2784 | 0.01341 | 0.01026 | 0.99477 |
| GroupKFold_2 | M2c_CatBoost | 16 | 2784 | 0.01417 | 0.01030 | 0.99416 |
| GroupKFold_2 | M5_PI_GeoAI_Ensemble | 16 | 2784 | 0.02409 | 0.01996 | 0.98313 |
| GroupKFold_3 | M0_CoupledODE | 15 | 2610 | 0.12665 | 0.10948 | 0.44447 |
| GroupKFold_3 | M1_SpatialGAM | 15 | 2610 | 0.01874 | 0.01303 | 0.98784 |
| GroupKFold_3 | M2a_LightGBM | 15 | 2610 | 0.01649 | 0.01232 | 0.99059 |
| GroupKFold_3 | M2b_XGBoost | 15 | 2610 | 0.01910 | 0.01311 | 0.98737 |
| GroupKFold_3 | M2c_CatBoost | 15 | 2610 | 0.01732 | 0.01232 | 0.98961 |
| GroupKFold_3 | M5_PI_GeoAI_Ensemble | 15 | 2610 | 0.02198 | 0.01765 | 0.98327 |
| GroupKFold_4 | M0_CoupledODE | 15 | 2610 | 0.13546 | 0.11775 | 0.38507 |
| GroupKFold_4 | M1_SpatialGAM | 15 | 2610 | 0.01560 | 0.01166 | 0.99184 |
| GroupKFold_4 | M2a_LightGBM | 15 | 2610 | 0.01356 | 0.01012 | 0.99384 |
| GroupKFold_4 | M2b_XGBoost | 15 | 2610 | 0.01400 | 0.01043 | 0.99343 |
| GroupKFold_4 | M2c_CatBoost | 15 | 2610 | 0.01463 | 0.01008 | 0.99282 |
| GroupKFold_4 | M5_PI_GeoAI_Ensemble | 15 | 2610 | 0.02376 | 0.01941 | 0.98108 |
| GroupKFold_5 | M0_CoupledODE | 15 | 2610 | 0.14518 | 0.13274 | 0.58532 |
| GroupKFold_5 | M1_SpatialGAM | 15 | 2610 | 0.01729 | 0.01268 | 0.99412 |
| GroupKFold_5 | M2a_LightGBM | 15 | 2610 | 0.01606 | 0.01237 | 0.99492 |
| GroupKFold_5 | M2b_XGBoost | 15 | 2610 | 0.01670 | 0.01291 | 0.99451 |
| GroupKFold_5 | M2c_CatBoost | 15 | 2610 | 0.01564 | 0.01084 | 0.99519 |
| GroupKFold_5 | M5_PI_GeoAI_Ensemble | 15 | 2610 | 0.02623 | 0.02205 | 0.98646 |


### 3.4 Diebold-Mariano Statistical Significance Matrix (p-values)

| model | M0_CoupledODE | M1_SpatialGAM | M2a_LightGBM | M2b_XGBoost | M2c_CatBoost | M2d_RandomForest | M3a_BiLSTM_Attn | M3b_DilatedTCN_Transformer | M4_RiverBasin_STGNN | M5_PI_GeoAI_Ensemble |
|---|---|---|---|---|---|---|---|---|---|---|
| M0_CoupledODE | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| M1_SpatialGAM | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0086 | 0.0000 | 0.0000 | 0.3334 | 0.0000 |
| M2a_LightGBM | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.1949 | 0.0003 | 0.0819 | 0.4969 | 0.0000 | 0.0000 |
| M2b_XGBoost | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0047 | 0.0001 | 0.0000 | 0.0000 |
| M2c_CatBoost | 0.0000 | 0.0000 | 0.1949 | 0.0000 | 1.0000 | 0.0000 | 0.0477 | 0.1688 | 0.0000 | 0.0000 |
| M2d_RandomForest | 0.0000 | 0.0086 | 0.0003 | 0.0000 | 0.0000 | 1.0000 | 0.0006 | 0.0009 | 0.0543 | 0.0000 |
| M3a_BiLSTM_Attn | 0.0000 | 0.0000 | 0.0819 | 0.0047 | 0.0477 | 0.0006 | 1.0000 | 0.0199 | 0.0000 | 0.0000 |
| M3b_DilatedTCN_Transformer | 0.0000 | 0.0000 | 0.4969 | 0.0001 | 0.1688 | 0.0009 | 0.0199 | 1.0000 | 0.0000 | 0.0000 |
| M4_RiverBasin_STGNN | 0.0000 | 0.3334 | 0.0000 | 0.0000 | 0.0000 | 0.0543 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| M5_PI_GeoAI_Ensemble | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |


### 3.5 Top Environmental & Climatic Drivers (SHAP Explainability)

| model | horizon_days | feature | mean_abs_shap | method | rank_in_horizon |
|---|---|---|---|---|---|
| M2a_LightGBM | 7 | risk_lag0 | 0.08769 | tree_shap | 1 |
| M2a_LightGBM | 7 | ode_I_human | 0.05338 | tree_shap | 2 |
| M2a_LightGBM | 7 | risk_lag30 | 0.01534 | tree_shap | 3 |
| M2a_LightGBM | 7 | lat | 0.01189 | tree_shap | 4 |
| M2a_LightGBM | 7 | risk_lag14 | 0.00714 | tree_shap | 5 |
| M2a_LightGBM | 7 | risk_lag7 | 0.00407 | tree_shap | 6 |
| M2a_LightGBM | 7 | prec_sum7 | 0.00272 | tree_shap | 7 |
| M2a_LightGBM | 7 | ode_I_Bsg | 0.00174 | tree_shap | 8 |
| M2a_LightGBM | 7 | prec_sum14 | 0.00152 | tree_shap | 9 |
| M2a_LightGBM | 7 | raw_fish_mult | 0.00141 | tree_shap | 10 |
| M2a_LightGBM | 7 | bio_12 | 0.00124 | tree_shap | 11 |
| M2a_LightGBM | 7 | cos_doy | 0.00093 | tree_shap | 12 |
| M2a_LightGBM | 7 | ov_prev_prior | 0.00093 | tree_shap | 13 |
| M2a_LightGBM | 7 | prec_sum30 | 0.00074 | tree_shap | 14 |
| M2a_LightGBM | 7 | sin_doy | 0.00073 | tree_shap | 15 |


---

## 4. Operational Early Warning (1–180 Days)

### 4.1 National Alert Summary Across All 12 Horizons

| Horizon (d) | Mean Risk | Critical Alert | Warning | Watch | Highest-Risk Province |
|---|---|---|---|---|---|
| 1 | 0.4075 | 0 | 468 | 1865 | Kalasin |
| 3 | 0.4102 | 0 | 930 | 1469 | Udon Thani |
| 5 | 0.4170 | 0 | 1698 | 886 | Nong Khai |
| 7 | 0.4299 | 50 | 2069 | 935 | Nong Khai |
| 10 | 0.4326 | 112 | 1919 | 987 | Nakhon Ratchasima |
| 15 | 0.4282 | 0 | 2014 | 862 | Roi Et |
| 20 | 0.4200 | 0 | 1718 | 813 | Amnat Charoen |
| 30 | 0.4208 | 0 | 1796 | 814 | Amnat Charoen |
| 45 | 0.4232 | 0 | 1823 | 831 | Amnat Charoen |
| 60 | 0.4212 | 0 | 1874 | 724 | Amnat Charoen |
| 90 | 0.4096 | 0 | 1599 | 892 | Amnat Charoen |
| 180 | 0.3670 | 0 | 51 | 1195 | Chiang Mai |


### 4.2 Top-15 Highest-Risk Provinces (7-Day Forecast Horizon)

| province_en | region | composite_risk_mean | composite_risk_max | n_critical_tambons | n_warning_tambons | dominant_species | alert_level | top_hotspot_tambon |
|---|---|---|---|---|---|---|---|---|
| Nong Khai | Northeast | 0.5936 | 0.6128 | 8 | 25 | Bsg | Warning | Khok Chang |
| Udon Thani | Northeast | 0.5931 | 0.6141 | 12 | 89 | Bsg | Warning | Wang Thong |
| Bueng Kan | Northeast | 0.5898 | 0.6160 | 11 | 25 | Bsg | Warning | Non Sila |
| Loei | Northeast | 0.5888 | 0.6107 | 3 | 62 | Bf | Warning | Nam Man |
| Nong Bua Lam Phu | Northeast | 0.5863 | 0.6041 | 0 | 43 | Bsg | Warning | Suwannakhuha |
| Sakon Nakhon | Northeast | 0.5861 | 0.6169 | 7 | 79 | Bsg | Warning | Khok Si |
| Kalasin | Northeast | 0.5845 | 0.6040 | 0 | 89 | Bsg | Warning | Thung Khlong |
| Nakhon Phanom | Northeast | 0.5832 | 0.5953 | 0 | 72 | Bsg | Warning | Lao Phatthana |
| Mukdahan | Northeast | 0.5781 | 0.5975 | 0 | 43 | Bsg | Warning | Ban Pao |
| Khon Kaen | Northeast | 0.5775 | 0.6027 | 0 | 108 | Bsg | Warning | Non Sombun |
| Roi Et | Northeast | 0.5770 | 0.5932 | 0 | 134 | Bsg | Warning | None |
| Uttaradit | North | 0.5756 | 0.6238 | 9 | 46 | Bf | Warning | Nam Ang |
| Phrae | North | 0.5749 | 0.5976 | 0 | 55 | Bf | Warning | Wiang Thong |
| Yasothon | Northeast | 0.5737 | 0.5943 | 0 | 60 | Bsg | Warning | Kut Chiang Mi |
| Chaiyaphum | Northeast | 0.5730 | 0.6052 | 0 | 76 | Bsg | Warning | Kut Lo |


---

## 5. 3-GCM CMIP6 Climate Projections & Outbreak Range-Shift Analytics (2020–2150)

Multi-model ensemble projections combine **MRI-ESM2-0**, **MIROC6**, and **BCC-CSM2-MR** (`SSP245`, `SSP585`) downscaled onto all 5,926 Tambons via WorldClim 30-arcsec delta-change. Targets `2125` and `2150` are explicitly flagged as **parametric extrapolations** (`is_extrapolation = True`) beyond the CMIP6 2081–2100 horizon.

| scenario | year | is_extrapolation | tmean_national_c | delta_t_vs_2020_c | mean_risk_base | mean_risk_scen | delta_mean_risk | centroid_shift_km | centroid_bearing_deg | centroid_compass | elevation_shift_m | Bsg_shift_km | Bsg_compass | Bf_shift_km | Bf_compass | Bss_shift_km | Bss_compass | n_emerging_hotspots | n_retreating_zones | n_species_turnover | n_critical_tambons | n_warning_tambons | strategy_summary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SSP245 | 2030 | No | 26.550 | -0.360 | 0.722 | 0.715 | -0.007 | 0.820 | 151.400 | SE | -0.430 | 0.630 | NE | 49.230 | S | 1.060 | W | 50 | 387 | 335 | 5317 | 445 | Risk centroid remains geographically stable (<5 km shift; ศูนย์กลางความเสี่ยงคงที่). 50 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 50 ตำบลเสี่ยงเพิ่มขึ้นใหม่). |
| SSP245 | 2040 | No | 27.030 | 0.110 | 0.722 | 0.712 | -0.010 | 0.490 | 116.300 | SE | 1.390 | 0.430 | NE | 22.780 | SW | 0.560 | S | 54 | 290 | 184 | 5225 | 569 | Risk centroid remains geographically stable (<5 km shift; ศูนย์กลางความเสี่ยงคงที่). 54 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 54 ตำบลเสี่ยงเพิ่มขึ้นใหม่). |
| SSP245 | 2050 | No | 27.500 | 0.590 | 0.722 | 0.698 | -0.024 | 4.570 | 34.700 | NE | 3.850 | 1.110 | NE | 31.350 | N | 6.170 | NE | 0 | 728 | 310 | 4413 | 1187 | Risk centroid remains geographically stable (<5 km shift; ศูนย์กลางความเสี่ยงคงที่). 728 Retreating Zones show reduced transmission pressure (พบ 728 ตำบลความเสี่ยงลดลง). |
| SSP245 | 2060 | No | 27.730 | 0.810 | 0.722 | 0.681 | -0.041 | 7.660 | 37.200 | NE | 6.300 | 3.020 | NE | 46.830 | N | 11.200 | NE | 0 | 1844 | 407 | 3797 | 1263 | Risk centroid shifts 7.7 km NE (ศูนย์กลางความเสี่ยงเคลื่อนตัว 7.7 กม. ไปทิศ NE). 1844 Retreating Zones show reduced transmission pressure (พบ 1844 ตำบลความเสี่ยงลดลง). |
| SSP245 | 2070 | No | 27.950 | 1.030 | 0.722 | 0.659 | -0.062 | 12.130 | 38.500 | NE | 9.610 | 6.410 | NE | 62.720 | N | 17.130 | N | 2 | 2451 | 486 | 3450 | 911 | Risk centroid shifts 12.1 km NE (ศูนย์กลางความเสี่ยงเคลื่อนตัว 12.1 กม. ไปทิศ NE). Upland/highland migration detected (+9.6 m elevation): expand B. funiculata & foothill stream surveillance (ขยายการเฝ้าระวังพื้นที่สูงและลำธาร). 2 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 2 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 2451 Retreating Zones show reduced transmission pressure (พบ 2451 ตำบลความเสี่ยงลดลง). |
| SSP245 | 2080 | No | 28.130 | 1.210 | 0.722 | 0.636 | -0.086 | 18.390 | 37.100 | NE | 13.200 | 12.110 | NE | 76.930 | N | 23.060 | N | 3 | 2941 | 546 | 3226 | 673 | Risk centroid shifts 18.4 km NE (ศูนย์กลางความเสี่ยงเคลื่อนตัว 18.4 กม. ไปทิศ NE). Upland/highland migration detected (+13.2 m elevation): expand B. funiculata & foothill stream surveillance (ขยายการเฝ้าระวังพื้นที่สูงและลำธาร). 3 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 3 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 2941 Retreating Zones show reduced transmission pressure (พบ 2941 ตำบลความเสี่ยงลดลง). |
| SSP245 | 2090 | No | 28.310 | 1.390 | 0.722 | 0.609 | -0.113 | 27.370 | 35.600 | NE | 17.790 | 21.230 | NE | 90.670 | N | 29.560 | N | 5 | 3909 | 582 | 3045 | 548 | Risk centroid shifts 27.4 km NE (ศูนย์กลางความเสี่ยงเคลื่อนตัว 27.4 กม. ไปทิศ NE). Upland/highland migration detected (+17.8 m elevation): expand B. funiculata & foothill stream surveillance (ขยายการเฝ้าระวังพื้นที่สูงและลำธาร). 5 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 5 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 3909 Retreating Zones show reduced transmission pressure (พบ 3909 ตำบลความเสี่ยงลดลง). |
| SSP245 | 2100 | No | 28.490 | 1.570 | 0.722 | 0.578 | -0.144 | 38.720 | 34.600 | NE | 23.430 | 32.980 | NE | 103.800 | N | 36.180 | N | 6 | 4647 | 601 | 2942 | 430 | Risk centroid shifts 38.7 km NE (ศูนย์กลางความเสี่ยงเคลื่อนตัว 38.7 กม. ไปทิศ NE). Upland/highland migration detected (+23.4 m elevation): expand B. funiculata & foothill stream surveillance (ขยายการเฝ้าระวังพื้นที่สูงและลำธาร). 6 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 6 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 4647 Retreating Zones show reduced transmission pressure (พบ 4647 ตำบลความเสี่ยงลดลง). |
| SSP245 | 2125 | Yes | 28.620 | 1.710 | 0.722 | 0.552 | -0.169 | 48.020 | 34.400 | NE | 28.230 | 42.720 | NE | 113.310 | N | 40.610 | N | 6 | 4990 | 637 | 2882 | 323 | Risk centroid shifts 48.0 km NE (ศูนย์กลางความเสี่ยงเคลื่อนตัว 48.0 กม. ไปทิศ NE). Upland/highland migration detected (+28.2 m elevation): expand B. funiculata & foothill stream surveillance (ขยายการเฝ้าระวังพื้นที่สูงและลำธาร). 6 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 6 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 4990 Retreating Zones show reduced transmission pressure (พบ 4990 ตำบลความเสี่ยงลดลง). |
| SSP245 | 2150 | Yes | 28.760 | 1.840 | 0.722 | 0.527 | -0.195 | 57.330 | 34.500 | NE | 33.380 | 52.460 | NE | 122.480 | N | 44.310 | N | 6 | 5301 | 673 | 2817 | 287 | Risk centroid shifts 57.3 km NE (ศูนย์กลางความเสี่ยงเคลื่อนตัว 57.3 กม. ไปทิศ NE). Upland/highland migration detected (+33.4 m elevation): expand B. funiculata & foothill stream surveillance (ขยายการเฝ้าระวังพื้นที่สูงและลำธาร). 6 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 6 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 5301 Retreating Zones show reduced transmission pressure (พบ 5301 ตำบลความเสี่ยงลดลง). |
| SSP585 | 2030 | No | 26.710 | -0.210 | 0.722 | 0.709 | -0.013 | 1.080 | 104.800 | E | 0.720 | 1.050 | NE | 47.640 | S | 0.940 | SW | 51 | 540 | 296 | 5142 | 513 | Risk centroid remains geographically stable (<5 km shift; ศูนย์กลางความเสี่ยงคงที่). 51 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 51 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 540 Retreating Zones show reduced transmission pressure (พบ 540 ตำบลความเสี่ยงลดลง). |
| SSP585 | 2040 | No | 27.270 | 0.350 | 0.722 | 0.699 | -0.023 | 1.450 | 78.300 | E | 3.210 | 1.370 | E | 23.220 | SW | 1.350 | S | 41 | 858 | 215 | 4660 | 860 | Risk centroid remains geographically stable (<5 km shift; ศูนย์กลางความเสี่ยงคงที่). 41 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 41 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 858 Retreating Zones show reduced transmission pressure (พบ 858 ตำบลความเสี่ยงลดลง). |
| SSP585 | 2050 | No | 27.820 | 0.910 | 0.722 | 0.669 | -0.053 | 6.940 | 45.700 | NE | 7.360 | 3.970 | E | 42.230 | N | 5.430 | N | 1 | 2028 | 434 | 3630 | 1136 | Risk centroid shifts 6.9 km NE (ศูนย์กลางความเสี่ยงเคลื่อนตัว 6.9 กม. ไปทิศ NE). 1 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 1 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 2028 Retreating Zones show reduced transmission pressure (พบ 2028 ตำบลความเสี่ยงลดลง). |
| SSP585 | 2060 | No | 28.250 | 1.340 | 0.722 | 0.626 | -0.095 | 14.910 | 45.300 | NE | 14.470 | 10.070 | E | 72.220 | N | 13.570 | N | 5 | 3672 | 556 | 3104 | 736 | Risk centroid shifts 14.9 km NE (ศูนย์กลางความเสี่ยงเคลื่อนตัว 14.9 กม. ไปทิศ NE). Upland/highland migration detected (+14.5 m elevation): expand B. funiculata & foothill stream surveillance (ขยายการเฝ้าระวังพื้นที่สูงและลำธาร). 5 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 5 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 3672 Retreating Zones show reduced transmission pressure (พบ 3672 ตำบลความเสี่ยงลดลง). |
| SSP585 | 2070 | No | 28.680 | 1.770 | 0.722 | 0.568 | -0.154 | 29.100 | 43.300 | NE | 25.630 | 22.890 | NE | 105.170 | N | 24.660 | N | 10 | 4850 | 677 | 2867 | 350 | Risk centroid shifts 29.1 km NE (ศูนย์กลางความเสี่ยงเคลื่อนตัว 29.1 กม. ไปทิศ NE). Upland/highland migration detected (+25.6 m elevation): expand B. funiculata & foothill stream surveillance (ขยายการเฝ้าระวังพื้นที่สูงและลำธาร). 10 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 10 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 4850 Retreating Zones show reduced transmission pressure (พบ 4850 ตำบลความเสี่ยงลดลง). |
| SSP585 | 2080 | No | 29.230 | 2.310 | 0.722 | 0.475 | -0.247 | 56.900 | 42.000 | NE | 45.780 | 51.070 | NE | 143.420 | N | 37.150 | N | 12 | 5605 | 775 | 2658 | 225 | Risk centroid shifts 56.9 km NE (ศูนย์กลางความเสี่ยงเคลื่อนตัว 56.9 กม. ไปทิศ NE). Upland/highland migration detected (+45.8 m elevation): expand B. funiculata & foothill stream surveillance (ขยายการเฝ้าระวังพื้นที่สูงและลำธาร). 12 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 12 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 5605 Retreating Zones show reduced transmission pressure (พบ 5605 ตำบลความเสี่ยงลดลง). |
| SSP585 | 2090 | No | 29.780 | 2.860 | 0.722 | 0.386 | -0.336 | 91.970 | 37.100 | NE | 65.310 | 83.310 | NE | 182.350 | N | 50.990 | N | 10 | 5780 | 862 | 1830 | 551 | Risk centroid shifts 92.0 km NE (ศูนย์กลางความเสี่ยงเคลื่อนตัว 92.0 กม. ไปทิศ NE). Upland/highland migration detected (+65.3 m elevation): expand B. funiculata & foothill stream surveillance (ขยายการเฝ้าระวังพื้นที่สูงและลำธาร). 10 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 10 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 5780 Retreating Zones show reduced transmission pressure (พบ 5780 ตำบลความเสี่ยงลดลง). |
| SSP585 | 2100 | No | 30.320 | 3.410 | 0.722 | 0.298 | -0.424 | 128.080 | 32.000 | NE | 82.180 | 108.650 | NE | 219.360 | N | 61.670 | N | 5 | 5863 | 903 | 679 | 377 | Risk centroid shifts 128.1 km NE (ศูนย์กลางความเสี่ยงเคลื่อนตัว 128.1 กม. ไปทิศ NE). Upland/highland migration detected (+82.2 m elevation): expand B. funiculata & foothill stream surveillance (ขยายการเฝ้าระวังพื้นที่สูงและลำธาร). 5 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 5 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 5863 Retreating Zones show reduced transmission pressure (พบ 5863 ตำบลความเสี่ยงลดลง). |
| SSP585 | 2125 | Yes | 31.420 | 4.500 | 0.722 | 0.125 | -0.597 | 163.860 | 23.400 | NE | 116.530 | 112.250 | NE | 285.250 | N | 67.790 | N | 3 | 5913 | 916 | 54 | 60 | Risk centroid shifts 163.9 km NE (ศูนย์กลางความเสี่ยงเคลื่อนตัว 163.9 กม. ไปทิศ NE). Upland/highland migration detected (+116.5 m elevation): expand B. funiculata & foothill stream surveillance (ขยายการเฝ้าระวังพื้นที่สูงและลำธาร). 3 Emerging Hotspot Tambons identified — pre-position stool screening & raw-fish food-safety campaigns (พบ 3 ตำบลเสี่ยงเพิ่มขึ้นใหม่). 5913 Retreating Zones show reduced transmission pressure (พบ 5913 ตำบลความเสี่ยงลดลง). |
| SSP585 | 2150 | Yes | 32.510 | 5.600 | 0.722 | 0.045 | -0.676 | 126.930 | 21.600 | N | 116.020 | 102.580 | NE | 332.160 | NW | 103.850 | N | 0 | 5924 | 983 | 2 | 3 | Risk centroid shifts 126.9 km N (ศูนย์กลางความเสี่ยงเคลื่อนตัว 126.9 กม. ไปทิศ N). Upland/highland migration detected (+116.0 m elevation): expand B. funiculata & foothill stream surveillance (ขยายการเฝ้าระวังพื้นที่สูงและลำธาร). 5924 Retreating Zones show reduced transmission pressure (พบ 5924 ตำบลความเสี่ยงลดลง). |


---

## 6. Reproducibility & Surveillance Platform

- **REST API (`src/webapp/backend/main.py`, port `8002`):** Exposes 10 endpoints covering Tambon metadata, 1–180d early warning, CMIP6 projections, live What-If scenario simulation (`POST /scenario/what_if`), outbreak migration summary, benchmark tables, SHAP drivers, and actionable surveillance alerts.
- **Interactive GeoAI Dashboard (`src/webapp/frontend/app.py`, port `8502`):** 5-tab Streamlit + Plotly application (Early Warning, 3-Species Life Cycle, Climate & Range Shift, Real-Time What-If Lab, Model Benchmark & Explainability).
- **Automated Verification (`tests/test_v3_platform.py`):** Verifies Tambon/graph integrity, finite lab calibration, 3-species SDM regional dominance, weather downscaling, anti-leakage benchmark checks, What-If MDA & warming response, and all FastAPI routes.

---

*Auto-generated by `src/reports/generate_research_report.py` from live OV-GeoAI-v3 artifacts.*
