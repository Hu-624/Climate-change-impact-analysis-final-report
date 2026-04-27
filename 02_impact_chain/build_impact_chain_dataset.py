import numpy as np
import pandas as pd
from pathlib import Path
import json


DATA_DIR = Path(r"e:\毕设\data")
CHAIN_DATA_DIR = DATA_DIR / "02_impact_chain"
SOCIETAL_DATA_DIR = DATA_DIR / "03_societal_layer"
SOCIETAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

CLIMATE_PATH = DATA_DIR / "01_midterm" / "merged_timeseries_world_wheat_1961_2020.csv"
GLACIER_PATH = CHAIN_DATA_DIR / "glacier_mass_balance_global.csv"
SEA_LEVEL_PATH = CHAIN_DATA_DIR / "sea_level_global.csv"
# 社会层原始表：由 03_societal_layer/download_societal_indicators.py 生成
SOCIO_PATH = SOCIETAL_DATA_DIR / "world_socio_indicators.csv"
OUT_PATH = CHAIN_DATA_DIR / "impact_chain_timeseries_1961_2020.csv"
# 社会层合并后的子表（仅洪涝/暴露/损失相关列，便于单独查看）
SOCIETAL_EXTRACT_PATH = SOCIETAL_DATA_DIR / "societal_indicators_merged_1961_2020.csv"
CONFIG_PATH = CHAIN_DATA_DIR / "impact_chain_config.json"


def load_weights() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    w = cfg.get("severity_weights", {})
    return {
        "CO2": float(w.get("CO2", 0.20)),
        "Temp": float(w.get("Temp", 0.20)),
        "GlacierLoss": float(w.get("GlacierLoss", 0.26)),
        "SeaLevel": float(w.get("SeaLevel", 0.12)),
        "Exposure": float(w.get("Exposure", 0.14)),
        "Damage": float(w.get("Damage", 0.08)),
    }


def zscore(s: pd.Series) -> pd.Series:
    std = s.std(ddof=0)
    if std == 0 or pd.isna(std):
        return s * 0.0
    return (s - s.mean()) / std


def main() -> None:
    weights = load_weights()
    climate = pd.read_csv(CLIMATE_PATH)
    glacier = pd.read_csv(GLACIER_PATH)
    sea_level = pd.read_csv(SEA_LEVEL_PATH)
    socio = pd.read_csv(SOCIO_PATH)

    climate["Year"] = pd.to_numeric(climate["Year"], errors="coerce")
    glacier["Year"] = pd.to_numeric(glacier["Year"], errors="coerce")
    sea_level["Year"] = pd.to_numeric(sea_level["Year"], errors="coerce")

    climate = climate.dropna(subset=["Year"]).copy()
    glacier = glacier.dropna(subset=["Year"]).copy()
    sea_level = sea_level.dropna(subset=["Year"]).copy()
    climate["Year"] = climate["Year"].astype(int)
    glacier["Year"] = glacier["Year"].astype(int)
    sea_level["Year"] = sea_level["Year"].astype(int)

    cols = ["Year", "Temp_anomaly", "CO2_ppm", "Wheat_production"]
    if "Precip_mm" in climate.columns:
        cols.append("Precip_mm")
    climate = climate[cols].copy()

    merged = climate.merge(glacier, on="Year", how="inner")
    merged = merged.merge(sea_level[["Year", "Sea_level_mm"]], on="Year", how="inner")
    socio["Year"] = pd.to_numeric(socio["Year"], errors="coerce")
    socio = socio.dropna(subset=["Year"])
    socio["Year"] = socio["Year"].astype(int)
    merged = merged.merge(
        socio[["Year", "Population", "GDP_usd"]], on="Year", how="left"
    )
    merged["Population"] = merged["Population"].ffill().bfill()
    merged["GDP_usd"] = merged["GDP_usd"].ffill().bfill()
    merged = merged.sort_values("Year").reset_index(drop=True)

    # 负值代表累计质量损失，转成“损失强度”正向指标便于链式解释
    merged["Glacier_loss_intensity_mwe"] = -merged["Glacier_mass_balance_mwe"]

    # ---------- 海平面 → 洪涝压力（无栅格淹没：用相对海平面上升作单调 proxy）----------
    # 基准：序列首年海平面（与样本起始年一致），表示“相对该年的累计上升量”
    sl0 = float(merged["Sea_level_mm"].iloc[0])
    merged["Flood_coastal_pressure_mm"] = merged["Sea_level_mm"] - sl0
    merged["Flood_coastal_pressure_mm"] = merged["Flood_coastal_pressure_mm"].clip(lower=0.0)

    # ---------- 人口暴露 proxy：标准化洪涝压力 × 标准化人口（全球尺度综合压力，非空间显式）----------
    merged["z_CO2"] = zscore(merged["CO2_ppm"])
    merged["z_Temp"] = zscore(merged["Temp_anomaly"])
    merged["z_GlacierLoss"] = zscore(merged["Glacier_loss_intensity_mwe"])
    merged["z_SeaLevel"] = zscore(merged["Sea_level_mm"])
    merged["z_Flood_pressure"] = zscore(merged["Flood_coastal_pressure_mm"])
    merged["z_Population"] = zscore(merged["Population"])
    merged["Exposure_proxy_raw"] = merged["z_Flood_pressure"] * merged["z_Population"]
    merged["z_Exposure"] = zscore(merged["Exposure_proxy_raw"])

    # ---------- 经济损失 proxy：GDP × 凸性洪涝压力（边际损失随水位上升放大，示意用）----------
    fp = merged["Flood_coastal_pressure_mm"].astype(float)
    convex = np.power(fp + 1.0, 1.25)
    merged["Economic_damage_proxy_raw"] = (
        merged["GDP_usd"].astype(float) * convex / 1e12
    )
    merged["z_Damage"] = zscore(merged["Economic_damage_proxy_raw"])

    # Severity：气候链 + 社会层 proxy
    merged["Severity_index"] = (
        weights["CO2"] * merged["z_CO2"]
        + weights["Temp"] * merged["z_Temp"]
        + weights["GlacierLoss"] * merged["z_GlacierLoss"]
        + weights["SeaLevel"] * merged["z_SeaLevel"]
        + weights["Exposure"] * merged["z_Exposure"]
        + weights["Damage"] * merged["z_Damage"]
    )

    soc_cols = [
        "Year",
        "Sea_level_mm",
        "Population",
        "GDP_usd",
        "Flood_coastal_pressure_mm",
        "z_Flood_pressure",
        "z_Population",
        "Exposure_proxy_raw",
        "z_Exposure",
        "Economic_damage_proxy_raw",
        "z_Damage",
        "Severity_index",
    ]
    merged[soc_cols].to_csv(SOCIETAL_EXTRACT_PATH, index=False, encoding="utf-8")

    merged.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print(f"Saved: {OUT_PATH}")
    print(
        "Rows:",
        len(merged),
        "| Year range:",
        f"{merged['Year'].min()}-{merged['Year'].max()}",
    )
    print("Societal extract:", SOCIETAL_EXTRACT_PATH)


if __name__ == "__main__":
    main()
