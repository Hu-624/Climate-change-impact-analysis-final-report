import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path(r"e:\毕设\data\01_midterm")

# ---------- 1. 读取 GISTEMP 全球年度温度异常 ----------
gistemp_path = DATA_DIR / "GLB.Ts+dSST.csv"
# 跳过第一行标题说明，从第二行真正的表头开始
gistemp = pd.read_csv(gistemp_path, skiprows=1)

# 确认包含 Year 列
if "Year" not in gistemp.columns:
    raise ValueError(f"GISTEMP 列名里没找到 'Year'，当前列：{gistemp.columns}")

# 使用全年平均列 J-D
annual_col = "J-D"
if annual_col not in gistemp.columns:
    raise ValueError(f"GISTEMP 里没找到 '{annual_col}' 列，当前列：{gistemp.columns}")

gistemp = gistemp[["Year", annual_col]].rename(
    columns={annual_col: "Temp_anomaly"}
)

# 只保留 1961–2020
gistemp = gistemp[(gistemp["Year"] >= 1961) & (gistemp["Year"] <= 2020)]

# ---------- 2. 读取 CO2（优先用已转换的 CSV，否则读 txt） ----------
co2_csv = DATA_DIR / "co2_annmean_mlo.csv"
co2_txt = DATA_DIR / "co2_annmean_mlo.txt"
if co2_csv.exists():
    co2 = pd.read_csv(co2_csv)
    if "mean" in co2.columns:
        co2 = co2.rename(columns={"mean": "CO2_ppm"})
    if "year" in co2.columns and "Year" not in co2.columns:
        co2 = co2.rename(columns={"year": "Year"})
    co2 = co2[["Year", "CO2_ppm"]]
else:
    co2 = pd.read_csv(
        co2_txt,
        comment="#",
        sep=r"\s+",
        header=None,
        names=["Year", "CO2_ppm", "uncertainty"]
    )
    co2 = co2[co2["CO2_ppm"] > 0][["Year", "CO2_ppm"]]
co2 = co2[(co2["Year"] >= 1961) & (co2["Year"] <= 2020)]

# ---------- 3. 读取 FAOSTAT（世界 + 小麦产量） ----------
faostat_path = DATA_DIR / "Production_Crops_Livestock_E_All_Data_(Normalized).csv"
faostat = pd.read_csv(faostat_path)

# 典型列名：Area, Item, Element, Year, Unit, Value, Flag
needed_cols = ["Area", "Item", "Element", "Year", "Unit", "Value"]
missing = [c for c in needed_cols if c not in faostat.columns]
if missing:
    raise ValueError(f"FAOSTAT 缺少列：{missing}，当前列：{faostat.columns}")

# 例子：世界（World），作物：Wheat，指标：Production
faostat_sel = faostat[
    (faostat["Area"] == "World") &
    (faostat["Item"] == "Wheat") &
    (faostat["Element"] == "Production")
].copy()

faostat_sel["Year"] = faostat_sel["Year"].astype(int)
faostat_sel = faostat_sel[(faostat_sel["Year"] >= 1961) & (faostat_sel["Year"] <= 2020)]

faostat_sel = faostat_sel[["Year", "Value", "Unit"]].rename(
    columns={"Value": "Wheat_production"}
)

# ---------- 4. 合并四个数据集（含降水） ----------
merged = gistemp.merge(co2, on="Year", how="inner")
merged = merged.merge(faostat_sel, on="Year", how="inner")

# 加入 GPCC 全球年降水（若存在）
precip_path = DATA_DIR / "precip_annual.csv"
if precip_path.exists():
    precip = pd.read_csv(precip_path)
    precip["Year"] = precip["Year"].astype(int)
    merged = merged.merge(precip[["Year", "Precip_mm"]], on="Year", how="inner")
    print("已合并降水列 Precip_mm")
else:
    print("未找到 precip_annual.csv，跳过降水合并")

out_path = DATA_DIR / "merged_timeseries_world_wheat_1961_2020.csv"
merged.to_csv(out_path, index=False)
print("保存合并结果到：", out_path)
print(merged.head())

# ---------- 5. 优化版画图 ----------
plt.style.use("seaborn-v0_8-whitegrid")

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

# 子图1：温度 & CO2
ax1 = axes[0]
ax1_2 = ax1.twinx()

ax1.plot(merged["Year"], merged["Temp_anomaly"],
         color="#d62728", linewidth=2, label="Temp anomaly (°C)")
ax1_2.plot(merged["Year"], merged["CO2_ppm"],
           color="#2ca02c", linewidth=2, label="CO₂ (ppm)")

ax1.set_ylabel("Temperature anomaly (°C)", color="#d62728", fontsize=11)
ax1_2.set_ylabel("CO₂ (ppm)", color="#2ca02c", fontsize=11)

ax1.set_title("Global temperature anomaly and CO₂ (1961–2020)", fontsize=13, pad=10)

# 合并图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1_2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

# 子图2：小麦产量（若有降水则同轴或另画）
ax2 = axes[1]
ax2.plot(merged["Year"], merged["Wheat_production"] / 1e6,
         color="#1f77b4", linewidth=2, marker="o", markersize=3,
         label="Wheat production (million tonnes)")
if "Precip_mm" in merged.columns:
    ax2_twin = ax2.twinx()
    ax2_twin.plot(merged["Year"], merged["Precip_mm"], color="#8c564b", linewidth=1.5, linestyle="--", label="Precip (mm)")
    ax2_twin.set_ylabel("Precipitation (mm)", fontsize=10, color="#8c564b")
    lines2, labels2 = ax2.get_legend_handles_labels()
    lines2t, labels2t = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines2 + lines2t, labels2 + labels2t, loc="upper left", fontsize=9)
else:
    ax2.legend(loc="upper left", fontsize=9)

ax2.set_ylabel("Wheat production (million tonnes)", fontsize=11)
ax2.set_xlabel("Year", fontsize=11)
ax2.set_title("World wheat production (1961–2020)" + (" + Global precip" if "Precip_mm" in merged.columns else ""), fontsize=13, pad=10)

# 统一美化
for ax in axes:
    ax.tick_params(axis="both", labelsize=9)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

plt.tight_layout()
fig_path = DATA_DIR / "fig_temp_co2_wheat_beautified.svg"
plt.savefig(fig_path, dpi=300)
print("保存美化后的图像到：", fig_path)