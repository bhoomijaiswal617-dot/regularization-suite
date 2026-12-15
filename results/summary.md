| Model | Epochs | Train acc | Val acc | Test acc | Test loss | Train-test gap |
|---|---|---|---|---|---|---|
| baseline | 200 | 1.000 | 0.973 | 0.980 | 0.122 | 0.020 |
| dropout | 200 | 1.000 | 0.973 | 0.978 | 0.205 | 0.022 |
| L2 weight decay | 200 | 1.000 | 0.978 | 0.978 | 0.078 | 0.022 |
| early stopping | 41 | 1.000 | 0.973 | 0.976 | 0.100 | 0.024 |
| all combined | 53 | 0.998 | 0.976 | 0.971 | 0.135 | 0.027 |
