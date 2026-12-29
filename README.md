# PumpHealth

**Which water pumps in Tanzania need attention?** PumpHealth predicts whether a pump works, needs repair or has failed, and puts pumps in the order a repair team should visit them.

[![CI](https://github.com/Emeriego/PumpHealth/actions/workflows/ci.yml/badge.svg)](https://github.com/Emeriego/PumpHealth/actions/workflows/ci.yml)

![PumpHealth dashboard with a map of pump failures by district](reports/figures/overview.jpg)

## Results

Measured on 11,873 pumps that were set aside before training.

| If a team visits the riskiest 20% of pumps | Visits that find a problem |
| --- | --- |
| Chosen by PumpHealth | **93%** |
| Chosen at random | 39% |

Dry pumps are left out of this table. About 97% of them have failed, so finding them takes no model.

- **Overall:** 80.8% accuracy and a macro-F1 of 0.675 over the three conditions. Always answering "functional" gets 54%.
- **In new areas:** accuracy drops to 75.8% and macro-F1 to 0.610 in wards the model has never seen. This is the fairer guess for real use.
- **Main weakness:** it finds only 26% of the pumps that work but need repair. They are 7% of the data and look much like working pumps.

| Model (5-fold cross-validation) | Macro-F1, known areas | Macro-F1, new areas |
| --- | --- | --- |
| **XGBoost (used)** | **0.676** | **0.610** |
| Random forest | 0.671 | 0.595 |
| Logistic regression | 0.576 | 0.563 |
| Always "functional" | 0.235 | 0.235 |

All numbers come from [`reports/metrics.json`](reports/metrics.json), which the training command writes.

## What the data shows

- **Water:** 97% of dry pumps have failed, against 28% of pumps with enough water.
- **Age:** 24% of pumps up to 5 years old have failed, and 61% of those over 30.
- **Payment:** where nobody pays for water 48% of pumps have failed. Where people pay yearly it is 19%.

These are patterns in the survey, not proof of a cause.

## Try it

You need Python 3.12 or newer. The trained model is included.

```bash
git clone https://github.com/Emeriego/PumpHealth.git
cd PumpHealth
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
streamlit run app/app.py
```

The dashboard has four screens: a map of failures, a check for one pump, an inspection plan from a CSV file, and the model's strengths and weaknesses.

To train the model again, [download the data](data/README.md) and run:

```bash
python -m pumphealth.train            # train, test and save
python -m pumphealth.train --compare  # also compare all models, takes several minutes
```

## How it works

```
survey rows → clean and build features → encode → XGBoost → probability of each condition
```

- **One pipeline.** Training and the dashboard use the same saved object, so they cannot prepare the data differently.
- **Zeros are not values.** The survey writes 0 for unknown years, heights and coordinates. These are treated as missing.
- **No leaking answers.** Districts, funders and installers are replaced by their pumps' outcome rates. The encoder is cross-fitted inside each fold, so a pump's own outcome never reaches its features.
- **Tested on new places.** One comparison hides whole wards, because pumps in one ward are alike and a random split makes a model look better than it is.

| Folder | Content |
| --- | --- |
| [`src/pumphealth`](src/pumphealth) | Data loading, features, models, training and prediction |
| [`app`](app) | Streamlit dashboard |
| [`tests`](tests) | Tests for the features, the model and every screen |
| [`notebooks`](notebooks) | The team's original exploration |

## Limits

- The survey ran mostly from 2011 to 2013. Pumps today may be different.
- The model estimates a pump's condition at the time of a survey. It does not forecast when a pump will fail.
- A low risk is no guarantee. Use the list to choose where to go first, not to skip a pump for good.

## Team and data

Built by **Godwin Ojukwu** and **Gamaliel Toka** at ReDI School. The data comes from Taarifa and the Tanzanian Ministry of Water, through DrivenData's [Pump it Up](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/) competition.
