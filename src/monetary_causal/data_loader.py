"""Reproducible World Bank WDI 2010-2024 panel data loader via wbgapi."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import wbgapi as wb

from .config import END_YEAR, RAW_PANEL_PATH, START_YEAR, WDI_INDICATORS


def _fetch_single_indicator(
    code: str,
    col_name: str,
    valid_economies: set[str],
    start_year: int,
    end_year: int,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Fetch a single WDI series across all sovereign economies in one paged call."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            records: list[tuple[str, int, float]] = []
            for row in wb.data.fetch(
                code,
                economy="all",
                time=range(start_year, end_year + 1),
                skipBlanks=True,
                params={"per_page": 20000},
            ):
                eco = row["economy"]
                if eco in valid_economies and row["value"] is not None:
                    yr = int(str(row["time"]).replace("YR", ""))
                    records.append((eco, yr, float(row["value"])))
            return pd.DataFrame(records, columns=["economy", "year", col_name])
        except Exception as exc:  # pragma: no cover - network retry fallback
            last_exc = exc
            if attempt < max_retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed to fetch WDI indicator {code}: {last_exc}")


def fetch_world_bank_panel(
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
    indicators: dict[str, str] | None = None,
    cache_path: Path = RAW_PANEL_PATH,
    refresh: bool = False,
    max_workers: int = 5,
    verbose: bool = True,
) -> pd.DataFrame:
    """Load or download the 2010-2024 sovereign economy World Bank panel via wbgapi.

    Excludes World Bank regional and income aggregates (`skipAggs=True`) to avoid
    double-counting and preserve a strictly sovereign country-year panel.

    Parameters
    ----------
    start_year, end_year : int
        Inclusive temporal bounds (default 2010-2024).
    indicators : dict[str, str], optional
        Mapping from WDI indicator code to internal column name.
    cache_path : Path
        Local CSV path where the fetched panel is cached for offline reproducibility.
    refresh : bool
        If True, bypass the local CSV cache and query the live World Bank API.
    max_workers : int
        Thread pool size for concurrent indicator retrieval.
    verbose : bool
        If True, log download progress to stdout.

    Returns
    -------
    pd.DataFrame
        Sorted country-year panel with economy metadata and raw WDI indicators.
    """
    indicators = indicators or WDI_INDICATORS
    cache_path = Path(cache_path)

    if cache_path.exists() and not refresh:
        if verbose:
            print(f"[data_loader] Loading cached World Bank panel from {cache_path}")
        df = pd.read_csv(cache_path)
        return df.sort_values(["economy", "year"]).reset_index(drop=True)

    t0 = time.time()
    if verbose:
        print(
            f"[data_loader] Querying World Bank WDI API ({start_year}-{end_year}) "
            f"for {len(indicators)} indicators via wbgapi..."
        )

    # Pre-warm wbgapi module-level caches before parallel threads execute
    wb.source.concepts(wb.db)
    wb.economy.aggregates()

    econ_rows = list(wb.economy.list(skipAggs=True))
    econ_meta = pd.DataFrame(
        [
            {
                "economy": e["id"],
                "country_name": e["value"],
                "region": e.get("region", ""),
                "income_level": e.get("incomeLevel", ""),
            }
            for e in econ_rows
        ]
    )
    valid_economies = set(econ_meta["economy"])

    frames: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(
                _fetch_single_indicator,
                code,
                col,
                valid_economies,
                start_year,
                end_year,
            ): (code, col)
            for code, col in indicators.items()
        }
        for fut in as_completed(future_map):
            code, col = future_map[fut]
            ind_df = fut.result()
            frames.append(ind_df)
            if verbose:
                print(f"  - Fetched {code:20s} ({col:20s}): {len(ind_df):4d} obs")

    # Merge all indicator frames on (economy, year)
    panel = frames[0]
    for frame in frames[1:]:
        panel = panel.merge(frame, on=["economy", "year"], how="outer")

    panel = (
        panel.merge(econ_meta, on="economy", how="left")
        .sort_values(["economy", "year"])
        .reset_index(drop=True)
    )

    # Canonical column order
    meta_cols = ["economy", "country_name", "region", "income_level", "year"]
    ind_cols = [c for c in indicators.values() if c in panel.columns]
    panel = panel[meta_cols + ind_cols]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(cache_path, index=False)
    if verbose:
        print(
            f"[data_loader] Saved {len(panel):,} raw rows across "
            f"{panel['economy'].nunique()} economies to {cache_path} "
            f"in {time.time() - t0:.1f}s."
        )
    return panel
