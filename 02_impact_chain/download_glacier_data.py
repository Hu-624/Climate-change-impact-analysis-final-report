import pandas as pd
from pathlib import Path


DATA_DIR = Path(r"e:\毕设\data\02_impact_chain")
DATA_DIR.mkdir(exist_ok=True)

OUT_PATH = DATA_DIR / "glacier_mass_balance_global.csv"

URLS = [
    "https://raw.githubusercontent.com/datasets/glacier-mass-balance/main/data/glaciers.csv",
    "http://www3.epa.gov/climatechange/images/indicator_downloads/glaciers_fig-1.csv",
]


def load_first_available(urls: list[str]) -> pd.DataFrame:
    last_error = None
    for url in urls:
        try:
            df = pd.read_csv(url)
            if len(df) > 0:
                print(f"Downloaded glacier data from: {url}")
                return df
        except Exception as exc:
            last_error = exc
            print(f"Failed downloading from {url}: {exc}")
    raise RuntimeError(f"Cannot download glacier dataset. Last error: {last_error}")


def main() -> None:
    raw = load_first_available(URLS)
    raw.columns = [str(c).strip() for c in raw.columns]

    rename_map = {
        "Mean cumulative mass balance": "Glacier_mass_balance_mwe",
        "Number of observations": "Glacier_observations",
    }
    df = raw.rename(columns=rename_map)

    need_cols = ["Year", "Glacier_mass_balance_mwe", "Glacier_observations"]
    for col in need_cols:
        if col not in df.columns:
            raise ValueError(f"Missing expected column: {col}. Available: {df.columns.tolist()}")

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Glacier_mass_balance_mwe"] = pd.to_numeric(df["Glacier_mass_balance_mwe"], errors="coerce")
    df["Glacier_observations"] = pd.to_numeric(df["Glacier_observations"], errors="coerce")

    df = df.dropna(subset=["Year", "Glacier_mass_balance_mwe"]).copy()
    df["Year"] = df["Year"].astype(int)
    df = df.sort_values("Year").reset_index(drop=True)

    df.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print(f"Saved: {OUT_PATH}")
    print(
        "Rows:",
        len(df),
        "| Year range:",
        f"{df['Year'].min()}-{df['Year'].max()}",
    )


if __name__ == "__main__":
    main()
