
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


class CarPriceModel:
    """
    Thin wrapper around sklearn's LinearRegression.
    Keeps state (trained model) without polluting globals.
    """

    def __init__(self):
        self.model = LinearRegression()
        self.is_trained = False

    def train(self, X, y, test_size=0.25, random_state=5):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        self.model.fit(X_train, y_train)
        self.is_trained = True

        y_pred = self.model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)

        return {
            "mse": mse,
            "train_size": len(X_train),
            "test_size": len(X_test),
        }

    def predict(self, features: list | np.ndarray) -> float:
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction.")

        features = np.array(features).reshape(1, -1)
        prediction = self.model.predict(features)
        return round(float(prediction[0]), 2)
