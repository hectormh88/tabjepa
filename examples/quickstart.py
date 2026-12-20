"""Quickstart: XGBoost-style classification and regression with TabJEPA."""

from __future__ import annotations

from sklearn.datasets import make_classification, make_regression
from sklearn.metrics import accuracy_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from tabjepa import TabJEPAClassifier, TabJEPARegressor


def main() -> None:
    # 1) Classification with preset="auto" and automatic readout selection
    X, y = make_classification(
        n_samples=2000, n_features=20, n_informative=12, n_redundant=4, random_state=42
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = TabJEPAClassifier(preset="fast", readout="auto", verbose=True, random_state=42)
    clf.fit(X_tr, y_tr)
    print(clf.explain_config())
    print(f"Test Accuracy: {accuracy_score(y_te, clf.predict(X_te)) * 100:.2f}%\n")

    # 2) Regression
    Xr, yr = make_regression(
        n_samples=1500, n_features=10, n_informative=6, noise=10.0, random_state=42
    )
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.2, random_state=42)

    reg = TabJEPARegressor(preset="fast", readout="auto", random_state=42)
    reg.fit(Xr_tr, yr_tr)
    print(f"Test RMSE: {root_mean_squared_error(yr_te, reg.predict(Xr_te)):.3f}")


if __name__ == "__main__":
    main()
