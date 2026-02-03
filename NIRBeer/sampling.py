from datetime import timedelta
from typing import Union

import numpy as np
import pandas as pd
import polars as pl
from pyparsing import warnings
from scipy.interpolate import PchipInterpolator

DataFrameLike = Union[pd.DataFrame, pd.DataFrame]


def _to_polars(df: DataFrameLike) -> pl.DataFrame:
    return pl.from_pandas(df) if isinstance(df, pd.DataFrame) else df


def _to_epoch_seconds(s: pl.Series) -> np.ndarray:
    """
        Return a numpy array of float seconds.
    """
    epoch_ms = s.dt.epoch("ms")
    return epoch_ms.cast(pl.Float64).to_numpy() / 1000.0


def _extract_time_external_value(df_external: pl.DataFrame,
                                 time_col_name: str,
                                 external_value_col_name: str
                                 ) -> tuple[np.ndarray, np.ndarray]:
    if df_external.is_empty():
        raise ValueError("Extract DataFrame is empty or contains only nulls.")

    time = _to_epoch_seconds(df_external[time_col_name])
    external_value = df_external[external_value_col_name].to_numpy()

    # Remove duplicates
    _, idx = np.unique(time, return_index=True)
    if len(idx) < len(time):
        idx = np.sort(idx)
        time = time[idx]
        external_value = external_value[idx]

    return time, external_value


def _build_pchip_interpolator(df_external: pl.DataFrame,
                              time_col_name: str,
                              external_value_col_name: str) -> PchipInterpolator:
    time, external_value = _extract_time_external_value(df_external,
                                                        time_col_name,
                                                        external_value_col_name
                                                        )

    return PchipInterpolator(time, external_value)


def _build_adaptive_time_grid(step_sizes: tuple[timedelta, timedelta], rate_values: tuple[float, float],
                              rate: np.ndarray, time_external: np.ndarray, valid: np.ndarray) -> np.ndarray:
    min_step = step_sizes[0].total_seconds()
    max_step = step_sizes[1].total_seconds()

    if min_step <= 0 or max_step <= 0:
        raise ValueError("min_step and max_step must be positive")

    low_rate = rate_values[0]
    high_rate = rate_values[1]

    if high_rate <= low_rate:
        raise ValueError("high_rate_per_hour must be > low_rate_per_hour")

    frac = (rate - low_rate) / (high_rate - low_rate)

    frac = np.clip(frac, 0.0, 1.0)
    steps = max_step - frac * (max_step - min_step)

    chunks = []
    for t_0, t_1, step in zip(time_external[:-1][valid], time_external[1:][valid], steps):
        if t_1 > t_0:
            chunks.append(np.arange(t_0, t_1, step))

    return np.concatenate(chunks) if chunks else np.array([], dtype=np.float64)


def _compute_rate(time_external: np.ndarray, value_external: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dt = np.diff(time_external)
    dv = np.abs(np.diff(value_external))

    valid = dt > 0
    rate = np.zeros_like(dt, dtype=np.float64)
    rate[valid] = 3600.0 * dv[valid] / dt[valid]

    return rate, valid


def _build_target_time_frame(
    target_seconds: np.ndarray,
    like_time_dtype: pl.DataType,
) -> pl.DataFrame:
    """
    Create a Polars DataFrame with a single column 'target_time' whose dtype
    matches the NIR time column (Datetime/Date/numeric).
    """
    if like_time_dtype in (pl.Datetime, pl.Date):
        # Polars stores Datetime as an integer count in its time unit.
        time_unit = getattr(like_time_dtype, "time_unit", "us")  # ns/us/ms
        factor = {"ns": 1_000_000_000, "us": 1_000_000, "ms": 1_000}.get(
            time_unit, 1_000_000
        )
        vals = (target_seconds * factor).astype(np.int64)
        return pl.DataFrame({"target_time": vals}).with_columns(
            pl.col("target_time").cast(pl.Int64).cast(like_time_dtype)
        )

    # numeric time axis
    return pl.DataFrame({"target_time": target_seconds.astype(np.float64)})


def select_spectra(
        df_spectra: DataFrameLike,
        df_external: DataFrameLike,
        df_header_names: tuple[str, str, str] = ("BatchName", "TimeStamp", "Eapp"),
        tolerance: timedelta = timedelta(minutes=5),
        step_sizes: tuple[timedelta, timedelta] = (timedelta(hours=1), timedelta(hours=12)),
        rate_values: tuple[float, float] = (0.01, 0.1)
) -> dict:
    """
    Args:
        df_spectra:
        df_external:
        df_header_names:
        tolerance:
        step_sizes:
        rate_values:

    Returns:

    """
    batchname_col_name, time_col_name, external_value_col_name = df_header_names

    df_spectra = _to_polars(df_spectra).sort(time_col_name).with_row_index("orig_row_idx")
    df_external = _to_polars(df_external).sort(time_col_name)

    batch_names = df_external[batchname_col_name].unique()

    selected_spectra = dict.fromkeys(batch_names)

    for batch_name in batch_names:
        df_batch_spectra = df_spectra.filter(pl.col(batchname_col_name) == batch_name)
        df_batch_external = df_external.filter(pl.col(batchname_col_name) == batch_name)

        pchip_interpolator = _build_pchip_interpolator(df_batch_external,
                                                       time_col_name,
                                                       external_value_col_name
                                                       )

        df_mandatory_data_points = df_batch_external.join_asof(
            df_batch_spectra,
            left_on=time_col_name,
            right_on=time_col_name,
            strategy="nearest",
            tolerance=tolerance,
        )

        missing = df_mandatory_data_points.filter(pl.col("orig_row_idx").is_null())
        if not missing.is_empty():
            n_miss = missing.height
            first_miss = missing[time_col_name][0]
            warnings.warn(
                f"{n_miss} extract measurements have no matching NIR spectrum in {batch_name} within {tolerance}."
                f"First miss at: {first_miss}. These measurements will not be represented.",
                UserWarning,
            )

        mandatory_idx = (
            df_mandatory_data_points.filter(pl.col("orig_row_idx").is_not_null())["orig_row_idx"]
            .unique()
            .to_numpy()
        )

        time_external = _to_epoch_seconds(df_batch_external[time_col_name])
        value_external = df_batch_external[external_value_col_name].to_numpy()

        rate, valid = _compute_rate(time_external, value_external)

        time_grid = _build_adaptive_time_grid(step_sizes, rate_values, rate, time_external, valid)

        if time_grid.size:
            nir_time_dtype = df_batch_spectra.schema[time_col_name]
            targets = _build_target_time_frame(time_grid, nir_time_dtype)

            adaptive = targets.join_asof(
                df_batch_spectra,
                left_on="target_time",
                right_on=time_col_name,
                strategy="nearest",
                # Optional safety: don't jump further than max_step
                tolerance=step_sizes[1]
            )

            adaptive_idx = (
                adaptive.filter(pl.col("orig_row_idx").is_not_null())["orig_row_idx"]
                .unique()
                .to_numpy()
            )
        else:
            adaptive_idx = np.array([], dtype=np.int64)

        final_idx = np.unique(np.concatenate([mandatory_idx, adaptive_idx])).astype(int)

        selected = (
            df_batch_spectra.filter(pl.col("orig_row_idx").is_in(final_idx))
            .drop("orig_row_idx")
            .sort(time_col_name)
        )

        t_sel_s = _to_epoch_seconds(selected[time_col_name])
        selected = selected.with_columns(
            pl.Series(f"{external_value_col_name}_interp", pchip_interpolator(t_sel_s))
        )

        selected_spectra[batch_name] = selected
    return selected_spectra


if __name__ == "__main__":
    df_dsa = pl.read_ipc("data/Beer_Analyzer_Data_full.feather")
    df_nir = pl.read_ipc("data/Fermentation_NIR_absorbance_full.feather")

    selected_spectra_dict = select_spectra(df_nir, df_dsa)



    selected_batch = selected_spectra_dict["01_Zwickelbier"]
    spectra_batch = df_nir.filter(pl.col("BatchName") == "01_Zwickelbier")
    external_batch = df_dsa.filter(pl.col("BatchName") == "01_Zwickelbier")

    print(selected_batch.shape)
    print(f"Input NIR rows: {spectra_batch.height}")
    print(f"Input Ext rows: {external_batch.height}")
    print(f"Selected NIR rows: {selected_batch.height}")

    #Verification: each extract point maps to a selected NIR (when available within tolerance)
    check = (
        df_dsa.filter(pl.col("BatchName") == "01_Zwickelbier").sort("TimeStamp")
        .join_asof(
            selected_batch.sort("TimeStamp").with_columns(
                pl.col("TimeStamp").alias("TimeStamp_NIR")
            ),
            left_on="TimeStamp",
            right_on="TimeStamp",
            strategy="nearest",
            tolerance=timedelta(minutes=5),
        )
        .select(["TimeStamp", "TimeStamp_NIR", "Eapp", "Eapp_interp"])
    )
    print(check)
    print("Unmatched Extract Measurements:", check["TimeStamp_NIR"].null_count())


