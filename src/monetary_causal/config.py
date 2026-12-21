"""Central configuration constants, WDI indicator codes, and paths."""

from pathlib import Path

# Deterministic random seed across all cross-fitting, ML learners, and refuters
RANDOM_SEED: int = 42

# Panel temporal window (inclusive)
START_YEAR: int = 2010
END_YEAR: int = 2024

# Repository paths
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR: Path = PROJECT_ROOT / "figures"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

RAW_PANEL_PATH: Path = DATA_RAW_DIR / "wb_wdi_panel_2010_2024.csv"
PROCESSED_PANEL_PATH: Path = DATA_PROCESSED_DIR / "estimation_panel.csv"
RESULTS_PLOT_PATH: Path = PROJECT_ROOT / "results.png"
DAG_PLOT_PATH: Path = FIGURES_DIR / "causal_dag.png"
SUMMARY_JSON_PATH: Path = OUTPUTS_DIR / "results_summary.json"
COMPARISON_CSV_PATH: Path = OUTPUTS_DIR / "model_comparison.csv"

# World Bank World Development Indicators (WDI) codes -> internal column names
WDI_INDICATORS: dict[str, str] = {
    "FP.CPI.TOTL.ZG": "cpi_inflation",        # Inflation, consumer prices (annual %)
    "FR.INR.RINR": "real_interest_rate",      # Real interest rate (%)
    "NY.GDP.MKTP.KD.ZG": "gdp_growth",        # GDP growth (annual %)
    "SL.UEM.TOTL.ZS": "unemployment",         # Unemployment, total (% of labor force, ILO)
    "FM.LBL.BMNY.ZG": "broad_money_growth",   # Broad money growth (annual %)
    "PA.NUS.FCRF": "exchange_rate",           # Official exchange rate (LCU per US$)
    "NY.GDP.PCAP.KD": "gdp_per_capita",       # GDP per capita (constant 2015 US$)
    "BN.CAB.XOKA.GD.ZS": "current_account_gdp",  # Current account balance (% of GDP)
    "FS.AST.PRVT.GD.ZS": "private_credit_gdp",   # Domestic credit to private sector (% of GDP)
    "NE.TRD.GNFS.ZS": "trade_openness",       # Trade (% of GDP) — sensitivity check
}

# Canonical treatment and outcome column names (baseline horizon h=1)
TREATMENT_COL: str = "real_rate_hike"
OUTCOME_COL: str = "cpi_inflation_lead1"

# Core macroeconomic confounding set W_t under Christiano-Eichenbaum-Evans (1999, 2005)
# recursive identification (predetermined / slow-moving contemporaneous macro state at t)
CORE_CONFOUNDERS: list[str] = [
    "cpi_inflation",
    "real_rate_lag1",
    "gdp_growth",
    "unemployment",
    "broad_money_growth",
    "fx_depreciation",
    "log_gdp_per_capita",
    "current_account_gdp",
    "private_credit_gdp",
]

# Sample trim bounds excluding hyperinflation / systemic monetary collapse regimes
# (standard macro practice following Bruno & Easterly 1998; Fischer, Sahay & Vegh 2002)
CPI_MIN: float = -10.0
CPI_MAX: float = 40.0
RIR_MIN: float = -30.0
RIR_MAX: float = 40.0
HIKE_MIN: float = -25.0
HIKE_MAX: float = 25.0
MIN_OBS_PER_COUNTRY: int = 3

# Cross-fitting and refutation configuration
N_CV_FOLDS: int = 5
REFUTATION_SIMULATIONS: int = 50
