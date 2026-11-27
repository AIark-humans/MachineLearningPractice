import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression


model = LinearRegression()
dataset = fetch_california_housing()
df = pd.DataFrame(data=dataset.data, columns=dataset.feature_names)
df["MedHouseValue"] = dataset.target
print(df.head())
input_feature = df["MedInc"]
model.fit(input_feature.to_frame("MedInc"), dataset.target)


def hypothesis(input_value, weight1, weight2):
    return input_value * weight2 + weight1


def regression(targets, rate, inputs, weight1, weight2):
    w1 = weight1
    w2 = weight2
    for value, target in zip(inputs, targets):
        error = target - hypothesis(value, w1, w2)
        w2 += rate * error * value
        w1 += rate * error
    return w1, w2


w1, w2 = regression(dataset.target, 1 / len(input_feature), input_feature, 0, 0)
x_line = np.linspace(np.min(input_feature), np.max(input_feature), 100)
y_line = hypothesis(x_line, w1, w2)
sklearn_line = model.coef_[0] * x_line + model.intercept_

plt.figure(figsize=(8, 5))
plt.scatter(input_feature, dataset.target, color="0.35", s=6, alpha=0.18)
plt.plot(x_line, y_line, color="tab:red", label="Custom gradient descent")
plt.plot(x_line, sklearn_line, color="tab:blue", linestyle="--", label="scikit-learn")
plt.xlabel("Median income (MedInc)")
plt.ylabel("Median house value ($100,000s)")
plt.legend()
plt.tight_layout()
plt.show()
