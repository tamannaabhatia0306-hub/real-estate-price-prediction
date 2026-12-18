"""Dataset loading utilities."""
from sklearn.datasets import fetch_california_housing
import pandas as pd


def load_housing_data(as_frame: bool = True):
    """Load California Housing data from scikit-learn's public dataset source.

    The first call may require an internet connection. scikit-learn caches the
    downloaded dataset for subsequent calls.
    """
    bunch = fetch_california_housing(as_frame=as_frame)
    if as_frame:
        frame = bunch.frame.copy()
        target = frame.pop("MedHouseVal")
        target.name = "MedHouseVal"
        return frame, target, bunch.DESCR
    return bunch.data, bunch.target, bunch.DESCR
