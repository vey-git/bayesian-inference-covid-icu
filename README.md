# COVID-19 ICU Admission Prediction — Bayesian Network

A probabilistic machine learning project that models ICU admission risk 
for COVID-19 patients using Bayesian networks and comparative inference methods.

## Overview
This project develops a Bayesian network trained on a real-world Brazilian 
hospital dataset (5,644 patients, 0.40% ICU admission rate) to estimate 
P(ICU=1 | clinical evidence) using both exact and approximate inference.

## Methods
- **Variable Elimination (VE)** — exact inference baseline
- **Rejection Sampling (RS)** — joint prior sampling with evidence rejection
- **Likelihood Weighting (LW)** — weighted sampling to avoid rejection
- **Gibbs Sampling (GS)** — Markov chain Monte Carlo inference

## Key Findings
- Gibbs Sampling was the only reliable approximate method under rare evidence
- RS accepted 0/500 samples for Q2 due to near-zero joint evidence probability
- LW collapsed under maximum-likelihood CPT estimation with severe class imbalance
- Increasing query length consistently degraded RS and LW while Gibbs remained stable

## Dataset
[COVID-19 diagnosis dataset](https://www.kaggle.com/einsteindata4u/covid19) 
— Hospital Israelita Albert Einstein, São Paulo, Brazil

## Requirements


## Usage
Run `main.py` to reproduce all experiments and figures.

## Module
COMP5023 Advanced Artificial Intelligence — Oxford Brookes University
