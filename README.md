# Machine Learning Practice

**Summary:** Exercises I used to learn regression, gradient descent and classification.

## Problem

I wanted to understand how basic machine learning algorithms work and compare my own implementations with library models.

## What I did

I wrote a linear regression model using gradient descent and used scikit-learn models for California housing and the Modified National Institute of Standards and Technology (MNIST) handwritten-digit dataset. I compared their test-set performance.

## Results

California housing test root-mean-square error (RMSE) (units of $100,000):

| Model | Test RMSE |
| --- | ---: |
| scikit-learn linear regression | 0.7738 |
| Custom linear regression | 0.7753 |
| Decision tree | 0.9982 |
| Random forest | 0.7395 |

MNIST:

| Model | Test accuracy |
| --- | ---: |
| Stochastic gradient descent (SGD) classifier | 88.86% |
| Random forest | 96.89% |

![In-sample single-feature regression comparison](https://github.com/AIark-humans/MachineLearningPractice/blob/main/linear_regression_comparison.png)

[Housing](https://github.com/AIark-humans/MachineLearningPractice/blob/main/california_housing_model.py) · [MNIST](https://github.com/AIark-humans/MachineLearningPractice/blob/main/digit_classification.py) · [Regression](https://github.com/AIark-humans/MachineLearningPractice/blob/main/linearReg.py) · [Technical notes](TECHNICAL_NOTES.md)