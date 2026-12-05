# Compress, Federate, Personalize

**Communication-efficient federated traffic forecasting on real LTE base-station measurements**

This folder contains the code and our results for a study of federated learning (FL) for short-term cellular traffic forecasting. Three LTE base stations in Barcelona jointly train a small LSTM that predicts their downlink and uplink traffic 2 minutes ahead, **without sharing raw data**. We measure:

- how much uplink traffic federated training generates,
- how much of it can be removed by compressing the model updates (8/4-bit quantization, Top-k sparsification with error feedback),
- whether one global model serves every cell, and what local fine-tuning changes.

Everything runs on a CPU from a single script: it downloads the data, trains all 13 methods with 5 random seeds, and writes the tables and plots.

<p align="center">
  <img src="results/reference/fig1_accuracy_vs_comm.png" width="80%">
</p>

---

## Key results

Averaged over the 3 base stations, mean ± std over 5 seeds. MAE is in Mb per 2-minute interval. *Uplink* is the total data sent from all base stations to the server during training.

| Method | DL MAE | UL MAE | Uplink (MB) |
|---|---|---|---|
| Persistence (ŷ<sub>t+1</sub> = y<sub>t</sub>) | 37.78 | 2.87 | – |
| Local-only (each BS alone) | 33.04 ± 0.21 | 2.51 ± 0.04 | 0 |
| Centralized (raw data pooled) | 33.50 ± 0.47 | 2.74 ± 0.32 | 1.01 (raw data) |
| FedAvg | 38.14 ± 4.18 | 3.20 ± 0.11 | 15.74 |
| FedProx | 34.21 ± 0.75 | 3.12 ± 0.09 | 15.74 |
| FedAvg + 8-bit | 37.51 ± 4.48 | 3.12 ± 0.10 | 3.94 |
| FedAvg + 4-bit | 37.21 ± 2.92 | 3.14 ± 0.08 | 1.97 |
| FedAvg + Top-10% | 37.03 ± 2.86 | 3.13 ± 0.13 | 2.31 |
| FedAvg + Top-1% | 40.69 ± 7.80 | 3.27 ± 0.14 | 0.23 |
| FedAvg + FT | 33.08 ± 0.33 | **2.43 ± 0.04** | 15.74 |
| FedProx + FT | **32.60 ± 0.06** | 2.45 ± 0.04 | 15.74 |
| FedAvg + 8-bit + FT | 33.12 ± 0.31 | 2.60 ± 0.35 | 3.94 |
| **FedAvg + Top-10% + FT** | 32.81 ± 0.11 | 2.44 ± 0.07 | **2.31** |

*+FT = the global model is fine-tuned locally at each base station after training, at no extra communication cost.*

**Main findings**

1. **A single global model is worse than training each cell alone.** FedAvg's error is concentrated at Les Corts, the most dissimilar cell (lowest traffic, recorded a year later): its DL error goes from 15.8 to 30.0 Mb.
2. **Local fine-tuning fixes it.** Every +FT variant matches or beats local training, and the spread across seeds drops by up to 70×.
3. **Compression becomes almost free with fine-tuning.** Top-10% + FT is within 0.7% of the best DL result while sending 6.8× less data than FedAvg. Top-1% (68×) is too aggressive.
4. **FL does not save bandwidth here.** With only ~23k training samples, uploading the raw data once (1.01 MB) is cheaper than any federated scheme. The case for FL in this setting is keeping RAN data at the base station.

<p align="center">
  <img src="results/reference/fig8_heatmap_vs_local.png" width="48%">
  <img src="results/reference/fig5_box_seeds.png" width="48%">
</p>

---

## Quick start

```bash
cd fl-traffic-forecasting        # the folder with the files below

python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# check that everything works (1 seed, 5 rounds, about 2 minutes)
python fl_traffic_forecasting.py --quick

# full experiment (5 seeds, 60 rounds, about 45-50 minutes on a laptop CPU)
python fl_traffic_forecasting.py
```

No GPU is needed. The first run downloads the dataset (about 4 MB) into `data/`.

> The `--quick` numbers are only a smoke test. With 5 rounds the federated models have not converged, so use the full run for real results.

### Options

| Flag | Default | Description |
|---|---|---|
| `--seeds 0 1 2 3 4` | 5 seeds | random seeds to run |
| `--rounds 60` | 60 | federated rounds (and epochs for local/centralized training) |
| `--quick` | off | 1 seed and 5 rounds, to test the setup |
| `--plots-only DIR` | – | rebuild all tables and plots from an existing results folder without retraining (retrains one model for the forecast plots, about 1 min) |

Example: `python fl_traffic_forecasting.py --plots-only results/reference`

---

## What the script does

```
fetching data  ->  pre-processing  ->  training (13 methods x seeds)  ->  results tables  ->  plots
```

1. **Fetching data.** Downloads the six CSV files (train/test for each base station) from the original dataset repository. If the direct download fails it falls back to `git clone`.
2. **Pre-processing.** Each base station is a client that keeps its own data and scaler:
   - PDCCH decoding gaps (0.8% of rows) are forward-filled, which never looks at future values
   - `log1p` on heavy-tailed features, then standardization fitted on local training data only
   - chronological split: train / last 15% of train for validation / official test file
   - sliding windows of 10 samples (20 min) of all 11 KPIs, used to predict the next DL and UL traffic
3. **Model.** LSTM(64) + MLP(32), 21,858 parameters (87 kB), Huber loss, Adam (lr 1e-3), batch 128.
4. **Methods.**
   - *Baselines:* persistence, local-only, centralized
   - *Federated:* FedAvg, FedProx (μ = 0.01), 3 clients, 60 rounds × 1 local epoch
   - *Compression of model updates:* stochastic 8/4-bit quantization, and Top-10%/Top-1% sparsification with error feedback. Every transmitted bit is counted, including indices and quantizer metadata.
   - *Personalization (+FT):* up to 10 epochs of local fine-tuning, with the number of epochs picked on each base station's own validation split
5. **Evaluation.** MAE, RMSE and NRMSE in original units (Mb per 2 minutes) on the held-out test set. Model selection uses validation data only.

---

## Outputs

Each run creates a new folder `results_<date_time>/` next to the script:

| File | Content |
|---|---|
| `results_tables.md` | main table and per-base-station table, ready to read |
| `summary.csv` | mean and std of all metrics per method |
| `per_client_results.csv` | every metric for every method, seed and base station |
| `curves.json` | validation loss and cumulative uplink per round |
| `run_info.json` | seeds, rounds, model size, runtime |
| `fig1` ... `fig10` | plots (see below) |

| Plot | What it shows |
|---|---|
| `fig1_accuracy_vs_comm` | DL error vs total uplink, global vs fine-tuned models |
| `fig2_convergence_vs_bytes` | validation loss vs cumulative uplink during training |
| `fig3_per_bs_mae` | DL error per base station |
| `fig4_forecasts` | measured vs predicted traffic, global vs fine-tuned |
| `fig5_box_seeds` | spread of results across seeds |
| `fig6_bar_improvement` | % improvement over persistence, DL and UL |
| `fig7_bar_communication` | uplink cost of each method |
| `fig8_heatmap_vs_local` | % error change vs local training, per base station and link |
| `fig9_radar_tradeoffs` | accuracy, communication, stability, fairness and data locality of six approaches (scores scaled relative to each other) |
| `fig10_box_errors` | per-sample test error, global vs fine-tuned |

Our results from the full run are in [`results/reference/`](results/reference/), so you can compare your run against them.

---

## Reproducibility

- All randomness (weight initialization, data shuffling, stochastic quantization) is seeded. Running the full experiment on the same machine gives identical numbers, and the reference results were reproduced exactly in two independent runs.
- PyTorch is limited to 2 CPU threads (`torch.set_num_threads(2)`). On a different CPU, OS or PyTorch version, floating-point differences can change individual numbers slightly. The conclusions should not change.
- Runtime of the reference run: 47.6 minutes on 2 CPU cores.

---

## Dataset

Real LTE measurements decoded from the Physical Downlink Control Channel (PDCCH) with a BladeRF software-defined radio and the OWL decoder, collected by CTTC in Barcelona. They are aggregated to 2-minute samples with 11 KPIs: DL/UL transport-block traffic (bits), number of active RNTIs, and mean/variance of DL/UL MCS and resource blocks.

| Base station | Area | Period | Train / Val / Test windows |
|---|---|---|---|
| El Born | touristic | Mar–Apr 2018 (7 days) | 3,554 / 628 / 1,049 |
| Les Corts | residential, near Camp Nou | Jan 2019 (12 days) | 5,849 / 1,033 / 1,723 |
| Poble Sec | residential | Feb–Mar 2018 (28 days) | 13,528 / 2,389 / 3,982 |

The data is **not included** in this folder. It is downloaded at run time from [vperifan/Federated-Time-Series-Forecasting](https://github.com/vperifan/Federated-Time-Series-Forecasting). If you use it, please cite the original works:

- V. Perifanis, N. Pavlidis, R.-A. Koutsiamanis, P. S. Efraimidis, "Federated learning for 5G base station traffic forecasting," *Computer Networks*, vol. 235, 109950, 2023.
- H. D. Trinh, L. Giupponi, P. Dini, "Mobile traffic prediction from raw data using LSTM networks," *IEEE PIMRC*, 2018.

---

## Files

```
fl-traffic-forecasting/
├── README.md                     # this file
├── requirements.txt              # python packages
├── fl_traffic_forecasting.py     # the whole pipeline: data, training, results, plots
└── results/
    └── reference/                # our results from the full run
```

Put the three files and the `results/` folder in one directory and follow the Quick start.
