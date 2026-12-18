import numpy as np
import pandas as pd
from src.features import HousingFeatureEngineer


def sample_frame():
    return pd.DataFrame({
        "MedInc": [3.0], "HouseAge": [20.0], "AveRooms": [6.0],
        "AveBedrms": [2.0], "Population": [100.0],
        "AveOccup": [4.0], "Latitude": [34.0], "Longitude": [-118.0],
    })


def test_feature_engineering_adds_expected_ratios():
    transformed = HousingFeatureEngineer().fit_transform(sample_frame())
    assert transformed.loc[0, "rooms_per_person_proxy"] == 1.5
    assert transformed.loc[0, "bedrooms_per_room"] == 2.0 / 6.0
    assert transformed.loc[0, "bedrooms_per_person_proxy"] == 0.5


def test_zero_denominators_are_handled_safely():
    frame = sample_frame()
    frame.loc[0, "AveRooms"] = 0.0
    frame.loc[0, "AveOccup"] = 0.0
    transformed = HousingFeatureEngineer().fit_transform(frame)
    values = transformed[[
        "rooms_per_person_proxy", "bedrooms_per_room",
        "bedrooms_per_person_proxy"
    ]].to_numpy()
    assert np.isfinite(values).all()
    assert (values == 0).all()
