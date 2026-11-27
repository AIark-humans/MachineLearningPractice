# MachineLearningPractice

I used these exercises to practice regression and classification with scikit-learn and to write gradient descent from scratch. The datasets are California housing and MNIST handwritten digits.

## Exercises

- `california_housing_model.py` predicts median house values for California census block groups. I compared my gradient descent model with scikit-learn's linear regression, decision tree, and random forest. I learned to split the data before selecting features and fitting the scaler.
- `digit_classification.py` classifies MNIST's 28 × 28 handwritten digit images with scikit-learn's stochastic gradient descent (SGD) and random forest classifiers. I compared their accuracy on the same held-out images and looked at individual predictions.
- `linearReg.py` fits median house value from median income in the California housing data. Writing my own slope and intercept updates helped me see how a gradient descent fit compares with scikit-learn's least-squares line.

## Setup and run

I ran the scripts with Python 3.14. Run these commands from the repository folder.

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
