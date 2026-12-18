"""Custom feature engineering for California Housing data."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add interpretable ratios while preserving original numeric columns.

    AveRooms, AveBedrms and AveOccup are already dataset averages. Ratios
    are therefore labelled as per-person/per-room proxies.
    """

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names_in_)
        result = X.copy()

        def safe_ratio(numerator, denominator):
            denominator = denominator.replace(0, np.nan)
            return (numerator.div(denominator)
                    .replace([np.inf, -np.inf], np.nan)
                    .fillna(0))

        result["rooms_per_person_proxy"] = safe_ratio(
            result["AveRooms"], result["AveOccup"]
        )
        result["bedrooms_per_room"] = safe_ratio(
            result["AveBedrms"], result["AveRooms"]
        )
        result["bedrooms_per_person_proxy"] = safe_ratio(
            result["AveBedrms"], result["AveOccup"]
        )
        return result

    def get_feature_names_out(self, input_features=None):
        names = list(input_features if input_features is not None
                     else self.feature_names_in_)
        return np.asarray(names + [
            "rooms_per_person_proxy",
            "bedrooms_per_room",
            "bedrooms_per_person_proxy",
        ], dtype=object)
