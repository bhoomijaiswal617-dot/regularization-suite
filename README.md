# Model Validation Suite with Regularization Experiments

A small suite that trains a neural network on the scikit-learn digits dataset, shows that it overfits, and compares dropout, L2 weight decay and early stopping.

## Problem

A model can fit its training data almost perfectly and still do worse on new data. This project measures that gap and tests three ways to reduce it, using separate train, validation and test sets.

## Setup

- **Data:** digits dataset (1797 images, 64 features, 10 classes), split 898 train / 449 validation / 450 test. The split is stratified, and features are standardized with a scaler fitted on the training set only, so no information leaks from validation or test.
- **Model:** MLP with two hidden layers of 256 units (ReLU), trained with Adam for up to 200 epochs.
- **Regularization:** dropout, L2 weight decay (Adam's `weight_decay`) and early stopping (patience 10, best weights restored).
- **Tuning:** dropout in {0.1, 0.3, 0.5, 0.7} and weight decay in {1e-5, 1e-4, 1e-3, 1e-2}, chosen by validation loss. The test set is used only once, for the final results. Chosen values: dropout 0.7, weight decay 0.001.

## How to run

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install scikit-learn matplotlib pytest
python src/experiments.py      # trains all models, saves plots and results/summary.md
python -m pytest -v            # 6 tests
```

## Project structure

```
src/data.py          data loading, splitting, scaling
src/models.py        MLP with optional dropout
src/train.py         training loop, L2, early stopping, evaluation
src/experiments.py   tuning, all experiments, plots, results table
tests/               6 tests for splits, dropout, early stopping, weight decay
results/             learning curves, comparison plot, summary table
```

## Results

![Learning curves](results/learning_curves.png)

![Validation loss comparison](results/validation_comparison.png)

| Model | Epochs | Train acc | Val acc | Test acc | Test loss | Train-test gap |
|---|---|---|---|---|---|---|
| baseline | 200 | 1.000 | 0.973 | 0.980 | 0.122 | 0.020 |
| dropout | 200 | 1.000 | 0.973 | 0.978 | 0.205 | 0.022 |
| L2 weight decay | 200 | 1.000 | 0.978 | 0.978 | 0.078 | 0.022 |
| early stopping | 41 | 1.000 | 0.973 | 0.976 | 0.100 | 0.024 |
| all combined | 53 | 0.998 | 0.976 | 0.971 | 0.135 | 0.027 |

## Findings

- The baseline overfits. Its training loss falls to almost 0, while its validation loss stops improving around epoch 30 and then slowly rises.
- None of the regularized models beat the baseline on test accuracy. All results lie between 0.971 and 0.980. The test set has 450 samples, so one sample is 0.22%, and these differences are within noise.
- L2 weight decay gave the lowest test loss (0.078 compared with 0.122 for the baseline).
- Early stopping reached almost the same accuracy after 41 epochs instead of 200, so it saves compute.
- Dropout with 0.7 had the worst test loss. 0.7 was the largest value in my search grid, so a wider search might change this result. I did not test the cause.
- Combining all three techniques gave the lowest test accuracy, so more regularization is not automatically better.

## Limitations

- Digits is an easy dataset and the baseline already reaches about 98%, so there was little overfitting to fix.
- Every result comes from one random seed. Running several seeds and reporting mean and standard deviation would show which differences are real.
- The best dropout value was at the edge of the search grid.

## Problems I faced

- I pasted two shell commands together and got `touch: invalid option -- 'p'`. Running them one at a time fixed it.
- `pytest` printed "no tests ran" because my test files were empty. I had not saved the code, and `wc -l` showed 0 lines.
- I deleted a test file by mistake and restored it with `git restore`.
- `git push` was rejected because the remote had a newer commit. I ran `git pull` and pushed again.