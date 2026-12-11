# Improving Climate-Responsive Building Design with Tuned Surrogate Models Under Future Climate Scenarios

Code and data for the expanded *Energies* (MDPI) article based on the SDEWES conference paper LA.SDEWES2026.00082,
"Optimising Climate-Responsive Building Design Using Surrogate Models and Neural Networks Under Future Climate Scenarios".

Archived at Zenodo: [doi:10.5281/zenodo.24021889](https://doi.org/10.5281/zenodo.24021889). The article DOI will be added on publication.

## What the workflow does

This is the second revised (R2) version of the workflow. Steps marked R1 and R2 were added in response to peer review.

| Step | Script | Output |
|---|---|---|
| 1. Morph future weather (delta shift; RH held constant); stretched and heat-island variants (R1) | `pipeline/make_weather.py`, `pipeline/make_weather_alt.py` | `work/epw/future/*.epw`, `work/epw/alt/*.epw`, `work/epw/deltas.csv` |
| 2. EnergyPlus model with hourly plant model; PV estimate; two-stage calibration to gross demand (R1) | `pipeline/model.py`, `pipeline/plant.py`, `pipeline/pv.py`, `pipeline/calibrate2.py` | `work/calib2.json` |
| 3. Design of experiments: 128 Sobol designs, then 72 infill designs near the first-round optima, x 36 climates | `pipeline/doe.py`, `pipeline/infill.py` | `work/doe.csv`, `work/infill.json` |
| 4. Outer loop: Bayesian (TPE) hyperparameter search; MLP ensemble, baselines, hold-outs | `pipeline/surrogate.py` | `work/hpo_*.csv`, `work/surrogate.json`, `work/models.pkl` |
| 5. NSGA-II: life-cycle cost, life-cycle carbon, thermal discomfort; screening and Sobol indices | `pipeline/optimise.py`, `pipeline/econ.py`, `pipeline/screen.py` | `work/opt.json`, `work/screen.csv`, `work/sobol_indices.csv` |
| 6. Verify candidates in EnergyPlus; regret-based robust design; cross-climate matrix | `pipeline/verify.py`, `pipeline/crosstest.py`, `pipeline/analyse.py` | `work/verify1.csv`, `work/opt_verified.json`, `work/cross_econ.csv` |
| 7. Design gain vs Sobol sample, all samples and as-built | `pipeline/gain.py`, `pipeline/gain_r1.py` | `work/gain.csv`, `work/gain_r1.csv` |
| 8. Equal-effort comparison: city MLPs, XGBoost, GP (R1) | `pipeline/fair_compare.py`, `pipeline/compare_fair.py` | `work/models_fair.pkl`, `work/fair_info.json`, `work/compare_fair.csv` |
| 9. Decision test with each surrogate, pooled near-optimal candidates, paired tests, error analysis (R1) | `pipeline/decision_fair.py`, `pipeline/decision_stats.py`, `pipeline/erroran.py` | `work/decision_fair.csv`, `work/cand_fair.csv`, `work/decision_stats.json`, `work/erroran.csv`, `work/reliability.csv` |
| 10. Comfort-weight sweep and direct robust optimisation (R1) | `pipeline/robust_opt.py` | `work/robust_weights.csv`, `work/robust_direct.csv` |
| 11. Calibration-set and weather-file sensitivity; plant and comfort sensitivity (R1) | `pipeline/sens_r1.py`, `pipeline/sens_post.py` | `work/calib_prop.csv`, `work/weather_alt.csv`, `work/sens_post.json`, `work/sens_gshp.csv` |
| 12. Monte Carlo on economic and carbon parameters (R1) | `pipeline/mc.py` | `work/mc.csv`, `work/mc_summary.csv` |
| 13. Learning curve with and without infill (R1) | `pipeline/lc_r1.py` | `work/lc_r1.csv` |
| 14. Numbers, figures and tables | `pipeline/results.py`, `pipeline/figures.py`, `pipeline/figures_r1.py` | `work/results.json`, `figures/`, `paper/tables/` |
| 15. Weather documentation: CMIP6 ensemble size and spread behind the deltas; heat statistics of every weather file (R2) | `pipeline/weather_doc.py` | `work/epw/cmip6_stats.csv`, `work/epw/weather_stats.csv` |
| 16. Saturday occupancy and zone-level comfort (worst zone, degree-hours, longest run); heated natural-ventilation variant (R2) | `pipeline/sat_recheck.py`, `pipeline/nvheat_recheck.py` | `work/sat_recheck.csv`, `work/nvheat_recheck.csv` |
| 17. Cost/carbon weights of the selections and robust designs; case-level gains; surrogate-EnergyPlus agreement; plant ageing (R2) | `pipeline/selection_r2.py`, `pipeline/sens_r2.py` | `work/selection_weights.csv`, `work/robust_costweights.csv`, `work/percase_r2.csv`, `work/selection_r2.json`, `work/sens_r2.json` |
| 18. Convergence (hypervolume by generation, 300-generation runs) and timing (R2) | `pipeline/conv_r2.py`, `pipeline/timing_r2.py` | `work/conv_r2.csv`, `work/conv_long_r2.csv`, `work/timing_r2.json` |
| 19. Decision test with further untuned and lightly tuned networks and a single tuned network (R2) | `pipeline/defaults_r2.py`, `pipeline/decision_stats_r2.py` | `work/defaults_info.json`, `work/erroran_defaults.csv`, `work/decision_defaults.csv`, `work/decision_stats_r2.json` |
| 20. R2 tables and figures | `pipeline/tables_r2.py`, `pipeline/figures_r2.py` | `work/tables_r2/`, `figures/fig7_matrix.pdf`, `figures/figA1_convergence.pdf` |

Two helper scripts rebuild intermediate files without repeating the expensive steps: `pipeline/regen_future.py` regenerates
the 32 future weather files from `work/epw/deltas.csv` (and checks them against `data/epw_sha256.txt`), and
`pipeline/retrain.py` rebuilds `work/models.pkl` from the stored hyperparameters in `work/surrogate.json`.

`work/` holds the numerical results reported in the article. The saved surrogates (`work/models.pkl`, `work/models_fair.pkl`) can be rebuilt by steps 4 and 8. Several steps save checkpoints (`work/fair_ckpt/`, `work/cand_chunks/`) and resume if interrupted.

## Reproduce

Tested on Linux x86-64 with Python 3.13 and EnergyPlus 25.1.0. The whole chain is about 15-20 hours on 2 cores, most of it EnergyPlus simulation; the R2 steps add about 3 hours. The R2 steps were run with optuna 5.1.0, pymoo 0.6.2 and xgboost 3.4.1; the 10-trial tuning of `defaults_r2.py` may select a different configuration with another optuna version.

```bash
pip install -r requirements.txt
bash scripts/setup.sh          # downloads EnergyPlus 25.1.0 and the pinned IPCC Atlas commit
# place the base weather files in work/epw/base/ -- see data/WEATHER_SOURCES.md
python3 scripts/check_setup.py # checks files, checksums and one test simulation
bash scripts/run_all.sh        # all steps; run from the repository root
```

`run_all.sh` keeps the existing `work/doe.csv` and resumes from it: delete that file to repeat every simulation.

## Layout

```
pipeline/   workflow scripts          data/       weather sources and checksums
scripts/    setup and run helpers     zones.json  zone geometry used by the model
work/       numerical results         figures/    article figures
```

## Data notes and limits

- **EnergyPlus model.** The IDF is generated by `pipeline/model.py` with a simplified geometry: two ground-floor volumes
  (outlines in `zones.json`), four upper storeys on a 51 x 51 m square and a roof plenum. Constructions, schedules and
  systems are set in the script. `work/library_asbuilt.idf` is the generated as-built model.
- **Measured energy data** in `pipeline/calibrate2.py` are the monthly billed values in Barceinas Xicoténcatl (2024).
  The bills are net of a 302.4 kWp campus PV system and include the library's share of the campus chilled-water plant; the model is calibrated to gross demand (bills plus estimated PV).
- **Map.** `pipeline/fig_map.py` needs Natural Earth country outlines and the `climatezones` data of the `kgc` R package in `mapdata/`; these are not distributed here.
- **Weather.** Base EPW files are not redistributed (third-party terms). Future EPW files are regenerated
  from the base files by step 1 and can be compared with `data/epw_sha256.txt`.
- **Costs, COPs and shading factors** in `pipeline/econ.py` and `pipeline/model.py` are modelling assumptions documented in the article.

## How to cite

See `CITATION.cff`. Please also cite the IPCC WGI Atlas regional dataset (Iturbide et al., 2022,
doi:10.1038/s41597-022-01739-y) when reusing the climate deltas.

## License

Code: MIT (`LICENSE`). Data and results in `work/`, `data/` and `figures/`: CC BY 4.0 (`LICENSE-DATA`).
EnergyPlus and the IPCC Atlas are downloaded separately under their own licenses and are not included.
