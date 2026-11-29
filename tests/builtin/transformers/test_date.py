"""Test: Buildin Date Transformers"""

from __future__ import annotations

import numpy as np
import pandas as pd

from skudio.builtin.transformers.date import DatePartsExtractor
from skudio.components.registry import default_registry


def test_date_parts_extractor_emits_expected_columns() -> None:
    """Test: date-parts extractor transformer."""
    df = pd.DataFrame({
        "signup": ["2019-01-15 09:30", "2019-06-30 23:59", "2025-12-31 00:00"],
    })

    tx = DatePartsExtractor(hour=True)
    out = tx.fit_transform(df)
    assert out.shape == (3, 5)

    # Column order: year, month, day, dayofweek, hour
    np.testing.assert_array_equal(out[:, 0], [2019, 2019, 2025])
    np.testing.assert_array_equal(out[:, 1], [1, 6, 12])
    np.testing.assert_array_equal(out[:, 2], [15, 30, 31])


def test_date_parts_extractor_handles_disabled_flags() -> None:
    """Test: date-parts extractor must handle disabled flags."""
    df = pd.DataFrame({"d": pd.to_datetime(["2024-01-15", "2024-02-20"])})
    tx = DatePartsExtractor(year=False, month=True, day=False, dayofweek=False, hour=False)
    out = tx.fit_transform(df)

    assert out.shape == (2, 1)
    names = tx.get_feature_names_out()
    assert list(names) == ["d_month"]


def test_date_parts_extractor_registered_in_default_registry() -> None:
    """Test: check date-parts extractor registered in the default registry."""
    reg = default_registry()
    meta = reg.get("skudio.builtin.transformers.DatePartsExtractor")
    assert meta.category == "preprocessing"
    cls = reg.resolve_class("skudio.builtin.transformers.DatePartsExtractor")
    assert cls is DatePartsExtractor
