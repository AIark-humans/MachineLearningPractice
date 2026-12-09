# Machine Learning Practice

I implemented linear regression with gradient descent and compared it with scikit-learn models on California housing data. In a second exercise, I compared two classifiers on handwritten digits from the Modified National Institute of Standards and Technology (MNIST) dataset.

## Results

### California housing

Root-mean-square error (RMSE) is measured in units of $100,000 on the test set.

| Model | Test RMSE |
| --- | ---: |
| scikit-learn linear regression | 0.7738 |
| Custom linear regression | 0.7753 |
| Decision tree | 0.9982 |
| Random forest | 0.7395 |

### MNIST handwritten digits

| Model | Test accuracy |
| --- | ---: |
| Stochastic gradient descent (SGD) classifier | 88.86% |
| Random forest | 96.89% |

<p align="center">
  <img src="linear_regression_comparison.png" alt="In-sample single-feature regression comparison" width="640">
</p>

[Housing](california_housing_model.py) · [MNIST](digit_classification.py) · [Regression](linearReg.py) · [Technical notes](TECHNICAL_NOTES.md)
