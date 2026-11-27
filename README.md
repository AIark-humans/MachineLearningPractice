# Machine Learning Practice

This repository contains exercises I used to learn machine learning, including regression, classification, and gradient descent. Some models use scikit-learn, while others explore the underlying algorithms directly. The exercises use California housing and MNIST handwritten digits.

## Exercises

| File | Description |
| --- | --- |
| [california_housing_model.py](california_housing_model.py) | California housing price prediction, comparing custom gradient descent with scikit-learn linear regression, decision tree, and random forest models. |
| [digit_classification.py](digit_classification.py) | MNIST handwritten digit classification using stochastic gradient descent (SGD) and random forest classifiers. |
| [linearReg.py](linearReg.py) | Single-feature linear regression of house value against median income, comparing custom gradient descent with scikit-learn's least-squares fit. |

I used the housing exercise to practice splitting the data before selecting features and fitting the scaler. Writing the slope and intercept updates in `linearReg.py` helped me understand the fit, while the digit exercise let me compare classifiers on the same held-out images.

## Setup and run

The recorded runs used Python 3.14. Run these commands from the repository folder.

```bash
python -m pip install -r requirements.txt
python california_housing_model.py
python digit_classification.py
python linearReg.py
```

scikit-learn downloads and caches each dataset on first use, so those runs require internet access. The digit classification and single-feature regression scripts open Matplotlib plots.

## Results

### California housing

I used seed 42 for the 80/20 split (16,512 training rows and 4,128 test rows). The script uses the four features with the highest training-set correlations with house value and fits the scaler on the training rows. Test root mean squared error (RMSE) is measured in units of $100,000. [California housing dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)

| Model | Test RMSE |
| --- | ---: |
| scikit-learn linear regression | 0.7738 |
| Custom linear regression | 0.7753 |
| Decision tree | 0.9982 |
| Random forest | 0.7395 |

### MNIST

I trained on the first 60,000 images and tested on the final 10,000. Accuracy is the percentage of test images classified correctly. [OpenML MNIST dataset](https://www.openml.org/d/554)

| Model | Test accuracy |
| --- | ---: |
| SGD classifier | 88.86% |
| Random forest | 96.89% |

### Single-feature regression

This in-sample plot compares two lines fitted to all 20,640 California housing rows.

![Median house value versus median income, with fitted lines from custom gradient descent and scikit-learn](linear_regression_comparison.png)

## Reference

Aurélien Géron's *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* was a study reference for the housing and digit exercises. [Companion notebooks](https://github.com/ageron/handson-ml3)
