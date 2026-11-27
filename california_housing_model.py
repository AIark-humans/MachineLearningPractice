import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


# Creating the data set
dataset = fetch_california_housing()
housing_data = pd.DataFrame(data=dataset.data, columns=dataset.feature_names)
housing_data["MedHouseValue"] = dataset.target
housing_data["RmBdrmRatio"] = housing_data["AveRooms"] / housing_data["AveBedrms"]
housing_data["PopBdrmRatio"] = housing_data["Population"] / housing_data["AveBedrms"]


class DataFrameSelector(BaseEstimator, TransformerMixin):
    def __init__(self, attribute_names):
        self.attribute_names = attribute_names

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[self.attribute_names].values


def split_sets(data, ratio):
    shuffled_indices = np.random.default_rng(42).permutation(len(data))
    test_set_size = int(len(data) * ratio)
    test_indices = shuffled_indices[:test_set_size]
    train_indices = shuffled_indices[test_set_size:]
    return data.iloc[train_indices], data.iloc[test_indices]


training_set, testing_set = split_sets(housing_data, 0.2)
targets = training_set["MedHouseValue"]
test_targets = testing_set["MedHouseValue"]

# Original correlation values and notes from the full housing dataset.
# MedInc           0.688075 <-- Kept corr > 0.3
# HouseAge         0.105623 <-- Kept due to small corr
# AveRooms         0.151948 <-- Kept due to small corr
# AveBedrms       -0.046701 <-- eliminated
# Population      -0.024650 <-- eliminated
# AveOccup        -0.023737 <-- eliminated
# Latitude        -0.144160 <-- eliminated
# Longitude       -0.045967 <-- eliminated
# MedHouseValue    1.000000 <-- eliminated (since its the target)
# RmBdrmRatio      0.383672 <-- Kept corr > 0.3
# PopBdrmRatio    -0.016603 <-- eliminated

# Keep the four features with the highest training-set correlations.
correlations = training_set.corr()["MedHouseValue"].drop("MedHouseValue")
num_attribs = correlations.nlargest(4).index.tolist()
num_pipeline = Pipeline([
    ("selector", DataFrameSelector(num_attribs)),
    ("std_scaler", StandardScaler()),
])
transformed_training_set = num_pipeline.fit_transform(training_set)
transformed_test_set = num_pipeline.transform(testing_set)


# Custom gradient descent model for practice
def hypothesis(inputs, weights):
    val = 0
    for i in range(len(inputs)):
        val += inputs[i] * weights[i]
    val += weights[-1]
    return val


def regression(targets, rate, all_inputs):
    weights = [0] * (all_inputs.shape[1] + 1)
    for _ in range(2):
        for i in range(len(targets)):
            inputs = all_inputs[i]
            error = targets.iloc[i] - hypothesis(inputs, weights)
            new_weights = []
            for k in range(len(inputs)):
                new_weights.append(weights[k] + rate * error * inputs[k])
            new_weights.append(weights[-1] + rate * error)
            weights = new_weights
    return weights


def predict(all_inputs, weights):
    output = []
    for inputs in all_inputs:
        output.append(hypothesis(inputs, weights))
    return output


# scikit-learn linear regression
lin_reg = LinearRegression()
lin_reg.fit(transformed_training_set, targets)
housing_predictions = lin_reg.predict(transformed_test_set)
lin_rmse = np.sqrt(mean_squared_error(test_targets, housing_predictions))

# Custom linear regression
weights = regression(targets, 0.001 / len(num_attribs), transformed_training_set)
home_housing_predictions = predict(transformed_test_set, weights)
new_lin_rmse = np.sqrt(mean_squared_error(test_targets, home_housing_predictions))

# scikit-learn decision tree
tree_reg = DecisionTreeRegressor(random_state=42)
tree_reg.fit(transformed_training_set, targets)
housing_predictions = tree_reg.predict(transformed_test_set)
tree_rmse = np.sqrt(mean_squared_error(test_targets, housing_predictions))

# scikit-learn random forest
forest_reg = RandomForestRegressor(random_state=42)
forest_reg.fit(transformed_training_set, targets)
housing_predictions = forest_reg.predict(transformed_test_set)
forest_rmse = np.sqrt(mean_squared_error(test_targets, housing_predictions))

print(f"scikit-learn linear regression test RMSE = {lin_rmse:.4f}")
print(f"Custom linear regression test RMSE = {new_lin_rmse:.4f}")
print(f"Decision tree test RMSE = {tree_rmse:.4f}")
print(f"Random forest test RMSE = {forest_rmse:.4f}")
