# Average Safety Hides Unsafe Patients in Automatic Fetal Ultrasound Biometry

Code for the paper by Hafiz Ali Ahmed and Arfan Jaffar (The Superior University, Lahore, Pakistan).

Automatic fetal biometry picks a frame from a patient's scan and measures it, or refers the patient to a sonographer. This repository contains PASS, a calibration layer that bounds the risk of each new patient rather than the average error, and ML-PASS, which certifies the reported measurement itself. It also contains every experiment, table and figure in the paper.

## Repository layout

```
src/
  pass_conformal.py         PASS, its envelope threshold, group and Mondrian versions, evaluation
  baselines.py              CRC, Learn then Test and other comparators used in the simulation
  simulate.py               simulation study, scenarios S1 to S4 (Appendix A)
  simulate_baselines.py     simulation study with the comparison methods (Appendix A)
tests/
  test_pass.py              unit tests and a Monte Carlo check of Theorem 1
experiments/
  01_frame_level.py                     frame-level results on ACOUSLIC-AI and PBF-US1 (Table 1, Figure 2a)
  02_train_scorers.py                   frame cache and end-to-end ConvNeXt-T scorer
  03_train_scorers_resnet50.py          ResNet-50 scorer (10 epochs)
  04_shift_and_ml_pass.py               distribution shift, label-free diagnostic and W-PASS (Table 4)
  05_segmentation_and_figure3.py        U-Net segmentation, measurement on predicted masks (Figure 3)
  06_baselines_multicentre_utility.py   SonoNet-64, CRC, LTT, SGR and Platt baselines (Table 2),
                                        external multicentre validation (Table 3), clinical utility (Figure 4)
figures_code/
  make_figures_1_2.py       Figures 1 and 2 from the saved results
  make_figure4.py           Figure 4 from results/workload_curve.csv
results/
  real_tertiles.csv         per-third violation rates, frame level
  e2e_summary.csv           measurement-level summary for the four scorers
  workload_curve.csv        workload and safety curve for Figure 4
```

## Installation

```
pip install -r requirements.txt
```

The experiments in `experiments/` also need PyTorch and a GPU:

```
pip install -r requirements-experiments.txt
```

## Quick check

```
pytest -q tests
```

## Simulation study (Appendix A)

```
cd src
python simulate.py --scenario 0 --reps 100
python simulate_baselines.py --scenario 0 --reps 60
```

Repeat for scenarios 1, 2 and 3.

## Real-data experiments

The six scripts in `experiments/` were run as single Kaggle notebook cells (GPU T4, Internet on). Run them in order. Each script writes its output to `/kaggle/working/pass_out`. Before running a later script, attach the output of the earlier one with "Add data", then "Your Work", then "Notebook Output Files".

| Script | Needs the output of | Approximate time |
|---|---|---|
| 01_frame_level.py | none | 1 to 3 h |
| 02_train_scorers.py | 01 (optional) | 6 to 8 h, resumable |
| 03_train_scorers_resnet50.py | 01 and 02 | 3 to 4 h |
| 04_shift_and_ml_pass.py | 01 | under 1 h |
| 05_segmentation_and_figure3.py | 03 | 1.5 to 2 h |
| 06_baselines_multicentre_utility.py | 05, and optionally 03 | 2.5 h with 03 attached, about 6 h without |

All data are downloaded by the scripts from their public sources.

| Dataset | Source |
|---|---|
| ACOUSLIC-AI | Zenodo record 12697994 |
| FETAL_PLANES_DB | Zenodo record 3904280 |
| PBF-US1 | Zenodo record 14193949 |
| Multicentre fetal biometry benchmark | UCL Research Data Repository, doi:10.5522/04/30819911 |

## Figures

After the experiments, or directly from the files in `results/`:

```
python figures_code/make_figures_1_2.py
python figures_code/make_figure4.py
```

Figure 3 is drawn by `experiments/05_segmentation_and_figure3.py`.

## Citation

If you use this code, please cite the paper. Citation details will be added on publication.

## License

MIT. See `LICENSE`.
