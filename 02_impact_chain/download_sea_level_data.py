import pandas as pd
from pathlib import Path


DATA_DIR = Path(r"e:\毕设\data\02_impact_chain")
DATA_DIR.mkdir(exist_ok=True)

OUT_PATH = DATA_DIR / "sea_level_global.csv"

URLS = [
    "https://raw.githubusercontent.com/datasets/sea-level-rise/main/data/epa-sea-level.csv",
    "http://www3.epa.gov/climatechange/images/indicator_downloads/sea-level_fig-1.csv",
]


def load_first_available(urls: list[str]) -> pd.DataFrame:
    last_error = None
    for url in urls:
        try:
            df = pd.read_csv(url)
            if len(df) > 0:
                print(f"Downloaded sea-level data from: {url}")
                return df
        except Exception as exc:
            last_error = exc
            print(f"Failed downloading from {url}: {exc}")
    raise RuntimeError(f"Cannot download sea-level dataset. Last error: {last_error}")


def main() -> None:
    raw = load_first_available(URLS)
    raw.columns = [str(c).strip() for c in raw.columns]

    noaa_col = "NOAA Adjusted Sea Level"
    csiro_col = "CSIRO Adjusted Sea Level"
    if noaa_col not in raw.columns and csiro_col not in raw.columns:
        raise ValueError(f"No sea-level value column found. Columns: {raw.columns.tolist()}")

    keep_cols = ["Year"]
    if noaa_col in raw.columns:
        keep_cols.append(noaa_col)
    if csiro_col in raw.columns:
        keep_cols.append(csiro_col)
    df = raw[keep_cols].copy()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    if noaa_col in df.columns:
        df[noaa_col] = pd.to_numeric(df[noaa_col], errors="coerce")
    if csiro_col in df.columns:
        df[csiro_col] = pd.to_numeric(df[csiro_col], errors="coerce")

    if noaa_col in df.columns and csiro_col in df.columns:
        # NOAA has better recent coverage; use CSIRO for earlier years.
        df["Sea_level_inches"] = df[noaa_col].fillna(df[csiro_col])
        source_note = "NOAA preferred, CSIRO as fallback"
    elif noaa_col in df.columns:
        df["Sea_level_inches"] = df[noaa_col]
        source_note = "NOAA only"
    else:
        df["Sea_level_inches"] = df[csiro_col]
        source_note = "CSIRO only"
    df = df.dropna(subset=["Year", "Sea_level_inches"]).copy()
    df["Year"] = df["Year"].astype(int)
    df = df.sort_values("Year").reset_index(drop=True)
    df["Sea_level_mm"] = df["Sea_level_inches"] * 25.4

    df.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print(f"Saved: {OUT_PATH}")
    print(
        "Rows:",
        len(df),
        "| Year range:",
        f"{df['Year'].min()}-{df['Year'].max()}",
        "| Source:",
        source_note,
    )


if __name__ == "__main__":
    main()
