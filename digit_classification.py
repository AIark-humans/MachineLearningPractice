import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score


mnist = fetch_openml("mnist_784", version=1, as_frame=True)
X, y = mnist.data, mnist.target.astype(int)

# MNIST's first 60,000 images are for training and the last 10,000 are for testing.
X_train, X_test = X.iloc[:60000], X.iloc[60000:]
y_train, y_test = y.iloc[:60000], y.iloc[60000:]
rng = np.random.default_rng(42)
shuffle_index = rng.permutation(len(X_train))
X_train, y_train = X_train.iloc[shuffle_index], y_train.iloc[shuffle_index]

# Multiclass classification with scikit-learn
sgd_clf = SGDClassifier(random_state=42)
forest_clf = RandomForestClassifier(random_state=42)
sgd_clf.fit(X_train, y_train)
forest_clf.fit(X_train, y_train)

sgd_predictions = sgd_clf.predict(X_test)
forest_predictions = forest_clf.predict(X_test)
print(f"SGD classifier test accuracy = {accuracy_score(y_test, sgd_predictions):.2%}")
print(f"Random forest test accuracy = {accuracy_score(y_test, forest_predictions):.2%}")

# Show examples from the test set alongside both classifiers' predictions.
some_digits = rng.choice(len(X_test), size=10, replace=False)
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
fig.suptitle("MNIST test examples")
for ax, index in zip(axes.flat, some_digits):
    some_digit_image = X_test.iloc[index].to_numpy().reshape(28, 28)
    ax.imshow(some_digit_image, cmap="binary", interpolation="nearest")
    ax.set_title(
        f"Actual {y_test.iloc[index]}\n"
        f"SGD {sgd_predictions[index]} | Forest {forest_predictions[index]}"
    )
    ax.axis("off")

fig.tight_layout()
plt.show()
