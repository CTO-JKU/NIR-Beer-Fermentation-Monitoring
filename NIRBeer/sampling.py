import numpy as np
import pandas as pd
import polars as pl
from scipy.interpolate import PchipInterpolator


def build_pchip_interpolator_pl(
    df_ext, time_col: str = "time", extract_col: str = "extract"
):
    """
    Build a PCHIP interpolator from extract measurement data.

    Parameters
    ----------
    df_ext : pl.DataFrame or pd.DataFrame
        DataFrame with at least columns [time_col, extract_col].
    time_col : str
        Column name of time (numeric).
    extract_col : str
        Column name of extract values.

    Returns
    -------
    pchip : PchipInterpolator
        PCHIP interpolator f(t) -> extract.
    df_ext_sorted_pl : pl.DataFrame
        Extract data sorted by time (ascending), as Polars DataFrame.
    """
    # Convert to Polars if needed
    if isinstance(df_ext, pd.DataFrame):
        df_ext_pl = pl.from_pandas(df_ext)
    elif isinstance(df_ext, pl.DataFrame):
        df_ext_pl = df_ext
    else:
        raise TypeError("df_ext must be a pandas or polars DataFrame")

    df_ext_sorted_pl = df_ext_pl.sort(time_col)

    t = df_ext_sorted_pl[time_col].to_numpy()
    y = df_ext_sorted_pl[extract_col].to_numpy()

    pchip = PchipInterpolator(t, y)

    return pchip, df_ext_sorted_pl


def compute_rate_dependent_step(
    rate: float, min_step: float, max_step: float, low_rate: float, high_rate: float
) -> float:
    """
    Map extract consumption rate to a time step for NIR sampling.

    rate : float
        Extract consumption rate (positive if decreasing).
    min_step : float
        Minimum time step (for highest rate).
    max_step : float
        Maximum time step (for lowest rate).
    low_rate : float
        Rate below which we use max_step (very slow change).
    high_rate : float
        Rate above which we use min_step (very fast change).
    """
    if rate <= low_rate:
        return max_step
    if rate >= high_rate:
        return min_step

    # Linear interpolation between (low_rate, max_step) and (high_rate, min_step)
    frac = (rate - low_rate) / (high_rate - low_rate)
    step = max_step - frac * (max_step - min_step)

    return step


def select_nir_spectra_pl(
    df_ext,
    df_nir,
    pchip: PchipInterpolator,
    time_col_ext: str = "time",
    extract_col: str = "extract",
    time_col_nir: str = "time",
    nir_nominal_dt: float = 0.04,
    min_step: float = 60,
    max_step: float = 100,
    low_rate: float = 0.1,
    high_rate: float = 3,
) -> pl.DataFrame:
    """
    Select NIR spectra based on extract consumption rate and proximity
    to extract measurement times. Returns a Polars DataFrame.

    Parameters
    ----------
    df_ext : pl.DataFrame or pd.DataFrame
        Extract measurement data.
    df_nir : pl.DataFrame or pd.DataFrame
        NIR spectra data.
    pchip : PchipInterpolator
        Interpolator f(t) giving extract at time t.
    time_col_ext : str
        Time column name in df_ext.
    extract_col : str
        Extract column name in df_ext.
    time_col_nir : str
        Time column name in df_nir.
    nir_nominal_dt : float
        Nominal NIR measurement interval (same unit as time).
    min_step, max_step, low_rate, high_rate :
        Parameters controlling rate-dependent sampling density.

    Returns
    -------
    df_nir_selected_pl : pl.DataFrame
        Subset of df_nir with an 'extract_interp' column (Polars).
    """

    # --- Convert to Polars if necessary ---
    if isinstance(df_ext, pd.DataFrame):
        df_ext_pl = pl.from_pandas(df_ext)
    elif isinstance(df_ext, pl.DataFrame):
        df_ext_pl = df_ext
    else:
        raise TypeError("df_ext must be a pandas or polars DataFrame")

    if isinstance(df_nir, pd.DataFrame):
        df_nir_pl = pl.from_pandas(df_nir)
    elif isinstance(df_nir, pl.DataFrame):
        df_nir_pl = df_nir
    else:
        raise TypeError("df_nir must be a pandas or polars DataFrame")

    # --- Sort by time ---
    df_ext_sorted = df_ext_pl.sort(time_col_ext)
    df_nir_sorted = df_nir_pl.sort(time_col_nir)

    # Convert to NumPy for the selection algorithm
    t_ext = df_ext_sorted[time_col_ext].to_numpy()
    e_ext = df_ext_sorted[extract_col].to_numpy()
    t_nir = df_nir_sorted[time_col_nir].to_numpy()

    selected_indices = set()

    # 1. Rate-based selection across intervals
    for i in range(len(t_ext) - 1):
        t_start = t_ext[i]
        t_end = t_ext[i + 1]
        e_start = e_ext[i]
        e_end = e_ext[i + 1]

        dt = t_end - t_start
        if dt <= 0:
            continue

        # Positive consumption rate if extract decreases
        rate = max(0.0, (e_start - e_end) / dt)

        step = compute_rate_dependent_step(
            rate,
            min_step=min_step,
            max_step=max_step,
            low_rate=low_rate,
            high_rate=high_rate,
        )

        # Create grid of target times in [t_start, t_end]
        n_steps = max(1, int(np.floor(dt / step)))
        target_times = t_start + np.arange(n_steps + 1) * (dt / n_steps)
        target_times = np.clip(target_times, t_start, t_end)

        for tt in target_times:
            # closest NIR index
            idx = np.searchsorted(t_nir, tt)
            cand_indices = []
            if idx < len(t_nir):
                cand_indices.append(idx)
            if idx > 0:
                cand_indices.append(idx - 1)
            if not cand_indices:
                continue
            best_idx = min(cand_indices, key=lambda j: abs(t_nir[j] - tt))
            selected_indices.add(best_idx)

    # 2. Ensure closest NIR around each real extract measurement is included
    half_window = 2.0 * nir_nominal_dt

    for t_meas in t_ext:
        idx = np.searchsorted(t_nir, t_meas)
        cand_indices = []
        if idx < len(t_nir):
            cand_indices.append(idx)
        if idx > 0:
            cand_indices.append(idx - 1)
        if not cand_indices:
            continue

        best_idx = min(cand_indices, key=lambda j: abs(t_nir[j] - t_meas))
        if abs(t_nir[best_idx] - t_meas) <= half_window:
            selected_indices.add(best_idx)

    # 3. Build Polars DataFrame for selected rows and assign interpolated extract
    selected_indices_sorted = sorted(selected_indices)

    # Use take to select rows by index
    df_nir_selected = df_nir_sorted[selected_indices_sorted]

    # Compute interpolated extract via PCHIP (NumPy) and add as new column
    t_sel = df_nir_selected[time_col_nir].to_numpy()
    extract_interp = pchip(t_sel)

    df_nir_selected = df_nir_selected.with_columns(
        pl.Series("Eapp_interp", extract_interp)
    )

    return df_nir_selected


if __name__ == "__main__":
    df_dsa = pl.read_ipc("data/Beer_Analyzer_Data_full.feather")
    df_nir = pl.read_ipc("data/Fermentation_NIR_absorbance_full.feather")

    # Select a single batch for testing
    batch_name = "01_Zwickelbier"
    df_dsa_batch = df_dsa.filter(pl.col("BatchName") == batch_name)
    df_nir_batch = df_nir.filter(pl.col("BatchName") == batch_name)

    # Example: df_ext_pl and df_nir_pl are Polars DataFrames

    # Build PCHIP interpolator
    pchip, df_ext_sorted_pl = build_pchip_interpolator_pl(
        df_dsa_batch, time_col="CumulativeTime", extract_col="Eapp"
    )

    # Select NIR spectra, result is Polars
    df_nir_selected_pl = select_nir_spectra_pl(
        df_ext=df_ext_sorted_pl,
        df_nir=df_nir_batch,
        pchip=pchip,
        time_col_ext="CumulativeTime",
        extract_col="Eapp",
        time_col_nir="CumulativeTime",
        nir_nominal_dt=0.04,  # if NIR is ~every 5 min
        min_step=2,
        max_step=10,
        low_rate=0.01,
        high_rate=0.08,
    )

    print(df_nir_selected_pl.head(10))

    # Plot extract_interp vs CumulativeTime

    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    plt.scatter(
        df_ext_sorted_pl["CumulativeTime"].to_numpy(),
        df_ext_sorted_pl["Eapp"].to_numpy(),
        color="red",
        label="Actual Extract Measurements",
    )
    plt.plot(
        df_nir_selected_pl["CumulativeTime"].to_numpy(),
        df_nir_selected_pl["Eapp_interp"].to_numpy(),
        "o-",
        label="Interpolated Extract (Selected NIR)",
        markersize=2,
    )

    plt.xlabel("Cumulative Time")
    plt.ylabel("Extract")
    plt.title(f"Extract Interpolation for Batch {batch_name}")
    plt.legend()
    plt.grid(True)
    plt.show()
