# Rainfall downscaling for Hirakud Dam (Mahanadi basin)

This is my B.Tech project (BTP) at IIT Kharagpur. The long-term goal is to forecast the water flowing into Hirakud Dam up to 30 days ahead in the monsoon. In BTP-1 I worked on the first part of that: the rain forecast.

ECMWF sub-seasonal rain forecasts come on a coarse 1.5° grid. I trained a CNN that turns them into rain on the 0.25° IMD grid over the catchment above the dam, and checked whether the result is really better than the raw forecast.

![Study area](figures/fig_study_area.png)

*The catchment (blue), the area I predict (orange box) and the ECMWF grid points (black dots).*

## My model (CNN 12)

- A ResNet-style CNN, based on the network of Dong et al. (2025).
- Input: the ensemble mean and spread of 18 ECMWF fields over 4 forecast days (144 channels).
- I trained one network for each of 4 lead windows (days 1-7, 8-15, 16-23, 24-30) with 3 random seeds each, so 12 networks in total.
- Loss: mean squared error plus a soft threat score, which gives extra weight to heavy rain.

![CNN 12](figures/fig_cnn_architecture.png)

**Data:** 19 monsoons (2004-2022, 532 forecasts). Training 2004-2015, validation 2016-2017, test 2018-2022 (140 forecasts).

## Results on the test years

These are for daily rain averaged over the catchment.

| | Raw ECMWF | CNN 12 |
|---|---|---|
| RMSE, days 1-7 (mm/day) | 8.60 | **8.10** |
| Correlation, days 1-7 | 0.65 | **0.70** |
| MSE skill score against climatology, days 1-7 | 0.40 | **0.46** |
| Bias, all days | +10.3% | **+2.1%** |

I also tested quantile mapping, a common correction method. It was worse than raw ECMWF in every lead window. The original design of Dong et al., with one network per ensemble member (CNN 40), did not beat raw ECMWF here either.

![RMSE by lead window](figures/fig_rmse_by_lead.png)

*Lower is better. The axis starts at 7, so the differences look bigger than they are.*

## Limits

- The gain is real only in days 1-7. It is borderline in days 8-15, and there is none after that.
- A simple ridge regression gets much of the first-week gain (RMSE 8.30). CNN 12 is a little better, but the difference is within chance.
- Heavy rain is not improved. For heavy 5-day blocks the bias is -44%, against -39% for raw ECMWF.
- Using 26 input fields instead of 18 gave no gain.
- I chose the input design after seeing test-year scores from earlier runs, so the gain may be slightly optimistic.

## Repo structure

```
notebooks/      1: data, 2: training CNN 12, 3: evaluation (start here)
notebooks/tools scripts that score CNN 40 and quantile mapping
cnn/            CNN 40 and quantile mapping
preprocessing/  ECMWF download and building the training data
configs/        paths and settings
figures/        figures used in this README and the report
```

## How to run

**The data is not in this repo.** It belongs to ECMWF and IMD, so I do not share it here. The notebooks are saved with their outputs, so you can read all the results on GitHub without running anything.

To run it yourself:

1. Install the packages with `pip install -r requirements.txt`.
2. Get the ECMWF sub-seasonal reforecasts (`preprocessing/download_s2s_dong.py`, needs a free ECDS account) and the IMD 0.25° daily rainfall. The other scripts in `preprocessing/` show how I turned them into the input files. A few intermediate files, such as the catchment mask (`basin.npz`), are not included, so a full rebuild from scratch needs some extra work.
3. Run the three notebooks in order. Training takes about 15 minutes per seed on a laptop GPU.

## Ongoing work (BTP-2)

**In progress, no results to report yet.** The next step is to feed the downscaled rain into a hydrology model and forecast the dam inflow.

## Credits

- **Vishal Meena:** design, training and evaluation of CNN 12, CNN 40, the ridge regression, rescaled ECMWF and quantile-mapping benchmarks, and data and date checks.
- **Akshat Garg:** companion BTP on the same catchment, using XGBoost and a probability layer (EMOS). That work is not in this repo.
- **Data preparation** (ECMWF reforecasts, IMD target grid, catchment mask) was done jointly in our project group.
- **Supervisor:** Prof. Chandranath Chatterjee, IIT Kharagpur.

AI coding assistants were used for much of the code and documentation; the research design, experiments and analysis are our own.

**Reference:** Dong, N. et al. (2025). Deep-learning-based sub-seasonal precipitation and streamflow ensemble forecasting over the source region of the Yangtze River. *Hydrology and Earth System Sciences*, 29, 2023-2042. https://doi.org/10.5194/hess-29-2023-2025
