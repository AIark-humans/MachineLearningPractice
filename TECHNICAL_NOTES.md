# Machine Learning Practice

This repository contains exercises I used to learn machine learning, including regression, classification, and gradient descent. Some models use scikit-learn, while others explore the underlying algorithms directly. The exercises use California housing and Modified National Institute of Standards and Technology (MNIST) handwritten digits.

## Exercises

| File | Description |
| --- | --- |
| [california_housing_model.py](california_housing_model.py) | California housing price prediction, comparing custom gradient descent with scikit-learn linear regression, decision tree, and random forest models. |
| [digit_classification.py](digit_classification.py) | MNIST handwritten digit classification using stochastic gradient descent (SGD) and random forest classifiers. |
| [linearReg.py](linearReg.py) | Single-feature linear regression of house value against median income, comparing custom gradient descent with scikit-learn's least-squares fit. |

I used the housing exercise to practice splitting the data before selecting features and fitting the scaler. Writing the slope and intercept updates in `linearReg.py` helped me understand the fit, while the digit exercise let me compare classifiers on the same held-out images.

## Results

### California housing

I used seed 42 for the 80/20 split (16,512 training rows and 4,128 test rows). The script uses the four features with the highest training-set correlations with house value and fits the scaler on the training rows. Root-mean-square error (RMSE) on the test set is measured in units of $100,000.

| Model | Test RMSE |
| --- | ---: |
| scikit-learn linear regression | 0.7738 |
| Custom linear regression | 0.7753 |
| Decision tree | 0.9982 |
| Random forest | 0.7395 |

### MNIST

I trained on the first 60,000 images and tested on the final 10,000. Accuracy is the percentage of test images classified correctly.

| Model | Test accuracy |
| --- | ---: |
| SGD classifier | 88.86% |
| Random forest | 96.89% |

### Single-feature regression

<p align="center">
  <a href="linear_regression_comparison.png"><img src="linear_regression_comparison.png" alt="Median house value versus median income, with fitted lines from custom gradient descent and scikit-learn" width="640"></a>
  <br>
  <em>In-sample comparison of lines fitted to all 20,640 California housing rows.</em>
</p>
