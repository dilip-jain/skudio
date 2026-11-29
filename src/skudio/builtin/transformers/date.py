"""Date Transformers"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class DatePartsExtractor(BaseEstimator, TransformerMixin):
    """Extract calendar parts from datetime columns.

    For each input column, emits a subset of ``year``, ``month``, ``day``,
    ``dayofweek``, and ``hour`` as numeric features.
    """

    # `feature_names_in_` / `n_features_in_` are set in fit() per sklearn's API.
    # pylint: disable=attribute-defined-outside-init

    def __init__(
        self,
        *,
        year: bool = True,
        month: bool = True,
        day: bool = True,
        dayofweek: bool = True,
        hour: bool = False,
    ) -> None:
        """Initialise the transformer with flags for each calendar part."""
        self.year = year
        self.month = month
        self.day = day
        self.dayofweek = dayofweek
        self.hour = hour

    def fit(self, x: Any, y: Any = None) -> DatePartsExtractor: # pylint: disable=unused-argument # sk...
        """Record input column names; no learned state."""
        df = self._to_frame(x)
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        self.n_features_in_ = df.shape[1]
        return self

    def transform(self, x: Any) -> np.ndarray:
        """Return an array with the enabled calendar parts per input column."""
        df = self._to_frame(x)
        parts = self._parts()
        out_cols: list[np.ndarray] = []
        for col in df.columns:
            series = pd.to_datetime(df[col], errors="coerce")
            for name in parts:
                out_cols.append(getattr(series.dt, name).to_numpy(dtype="float64"))
        if not out_cols:
            return np.empty((len(df), 0), dtype="float64")
        return np.column_stack(out_cols)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return the emitted feature names, one per (column, part) pair."""
        names = (
            list(input_features)
            if input_features is not None
            else list(getattr(self, "feature_names_in_", []))
        )
        parts = self._parts()
        return np.asarray(
            [f"{col}_{p}" for col in names for p in parts],
            dtype=object,
        )

    def _parts(self) -> list[str]:
        flags = [
            ("year", self.year),
            ("month", self.month),
            ("day", self.day),
            ("dayofweek", self.dayofweek),
            ("hour", self.hour),
        ]
        return [name for name, on in flags if on]

    @staticmethod
    def _to_frame(x: Any) -> pd.DataFrame:
        if isinstance(x, pd.DataFrame):
            return x
        arr = np.asarray(x)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return pd.DataFrame(arr)
