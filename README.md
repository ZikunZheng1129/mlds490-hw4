# MLDS 490 · Assignment 4

Genetic algorithms and Bayesian optimization tune the mini-batch size and hidden activation of a FEMNIST digit classifier.

**[Read the report (PDF)](hw4_report.pdf)**

| Method | Batch size | Activation | Test macro-F1 |
| --- | ---: | --- | ---: |
| Genetic algorithm | 20 | ReLU | 0.9404 |
| Bayesian optimization | 59 | ReLU | 0.9375 |

## Run

Use Python 3.13 and place `Assignment3-data.zip` in the repository root.

```sh
python -m pip install -r requirements.txt
python prepare_digits.py Assignment3-data.zip data
python run.py --data data
```

The report includes the validation commands and experiment details.
