# -*- coding: utf-8 -*-
"""
模型对比：线性回归 vs 随机森林 vs 梯度提升（任务书中的 RF/GBM）
"""
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = Path(r"e:\毕设\data\01_midterm")
OUT_DIR = Path(r"e:\毕设\output\01_midterm")
OUT_DIR.mkdir(parents=True, exist_ok=True)

merged_path = DATA_DIR / "merged_timeseries_world_wheat_1961_2020.csv"
df = pd.read_csv(merged_path)

feature_names = [c for c in ["Temp_anomaly", "CO2_ppm", "Precip_mm"] if c in df.columns]
if not feature_names:
    feature_names = ["Temp_anomaly", "CO2_ppm"]
X = df[feature_names]
y = df["Wheat_production"]

n = len(df)
split_idx = int(n * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
years_test = df["Year"].iloc[split_idx:].tolist()

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ---------- 训练三个模型 ----------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42),
}

results = []
preds = {}

for name, model in models.items():
    if name == "Linear Regression":
        model.fit(X_train_s, y_train)
        pred = model.predict(X_test_s)
    else:
        model.fit(X_train, y_train)  # 树模型用原始特征
        pred = model.predict(X_test)
    preds[name] = pred
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)
    results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})

# ---------- 结果表 ----------
res_df = pd.DataFrame(results)
print("\n模型对比（测试集）:")
print(res_df.to_string(index=False))

# ---------- 特征重要性（RF / GB） ----------
print("\n特征重要性:")
for name in ["Random Forest", "Gradient Boosting"]:
    model = models[name]
    imp = model.feature_importances_
    print(f"  {name}:")
    for f, i in zip(feature_names, imp):
        print(f"    {f}: {i:.4f}")

# ---------- 写入报告用文本 ----------
lines = [
    "=" * 60,
    "模型对比结果（气候 → 全球小麦产量）",
    "=" * 60,
    "",
    "测试集性能（训练期 1961–约2008，测试期 约2009–2020）",
    "",
    res_df.to_string(index=False),
    "",
    "特征重要性（Random Forest / Gradient Boosting）",
]
for name in ["Random Forest", "Gradient Boosting"]:
    model = models[name]
    imp = model.feature_importances_
    lines.append(f"  {name}: " + ", ".join(f"{f}={i:.3f}" for f, i in zip(feature_names, imp)))
lines.extend(["", "=" * 60])

report_path = OUT_DIR / "model_comparison_results.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\n报告摘要已保存:", report_path)

# ---------- 可视化（优化版：分图、大字体、清晰图例） ----------
plt.rcParams["font.size"] = 11

# 图1：测试期 实际 vs 三种模型预测（主图，更醒目）
fig1, ax1 = plt.subplots(figsize=(11, 5))
ax1.plot(years_test, y_test.values / 1e6, "o-", color="#111111", linewidth=2.5, markersize=8, label="Actual", zorder=5)

colors = {"Linear Regression": "#1f77b4", "Random Forest": "#ff7f0e", "Gradient Boosting": "#2ca02c"}
styles = ["--", "-.", ":"]
for (name, pred), sty in zip(preds.items(), styles):
    ax1.plot(years_test, pred / 1e6, sty, color=colors[name], linewidth=2, markersize=5, label=name)

ax1.set_xlabel("Year", fontsize=12)
ax1.set_ylabel("Wheat production (million tonnes)", fontsize=12)
ax1.set_title("Test period: Actual vs Predicted by model", fontsize=13, pad=10)
ax1.legend(loc="upper left", fontsize=10, framealpha=0.9)
ax1.grid(True, alpha=0.35, linestyle="--")
ax1.set_axisbelow(True)
for spine in ["top", "right"]:
    ax1.spines[spine].set_visible(False)
plt.tight_layout()
fig1.savefig(OUT_DIR / "fig_model_comparison_timeseries.svg", dpi=300)
plt.close()

# 图2：R² 与 RMSE 分开画，避免双 Y 轴混淆
fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(10, 4))
x = np.arange(len(res_df))
labels = ["Linear\nRegression", "Random\nForest", "Gradient\nBoosting"]
w = 0.5
ax2a.bar(x, res_df["R2"], width=w, color=["#1f77b4", "#ff7f0e", "#2ca02c"], edgecolor="black", linewidth=0.5)
ax2a.set_xticks(x)
ax2a.set_xticklabels(labels, fontsize=10)
ax2a.set_ylabel("R2", fontsize=12)
ax2a.set_title("R2 (higher is better)", fontsize=12)
ax2a.set_ylim(min(0, res_df["R2"].min() - 0.1), res_df["R2"].max() + 0.05)
ax2a.axhline(0, color="gray", linewidth=0.8, linestyle="--")
ax2a.grid(True, alpha=0.3, axis="y")

ax2b.bar(x, res_df["RMSE"] / 1e6, width=w, color=["#1f77b4", "#ff7f0e", "#2ca02c"], edgecolor="black", linewidth=0.5)
ax2b.set_xticks(x)
ax2b.set_xticklabels(labels, fontsize=10)
ax2b.set_ylabel("RMSE (million tonnes)", fontsize=12)
ax2b.set_title("RMSE (lower is better)", fontsize=12)
ax2b.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
fig2.savefig(OUT_DIR / "fig_model_comparison_metrics.svg", dpi=300)
plt.close()

# 图3：预测 vs 实际 散点（带 y=x 线，看偏差）
fig3, ax3 = plt.subplots(figsize=(6, 5))
mn, mx = y_test.min() / 1e6, y_test.max() / 1e6
ax3.plot([mn, mx], [mn, mx], "k--", linewidth=2, label="Perfect fit (y=x)", zorder=2)
for name, pred in preds.items():
    ax3.scatter(y_test.values / 1e6, pred / 1e6, s=55, label=name, color=colors[name], alpha=0.9, edgecolors="k", linewidths=0.5)
ax3.set_xlabel("Actual (million tonnes)", fontsize=12)
ax3.set_ylabel("Predicted (million tonnes)", fontsize=12)
ax3.set_title("Predicted vs Actual (test set)", fontsize=13, pad=10)
ax3.legend(loc="upper left", fontsize=9, framealpha=0.9)
ax3.grid(True, alpha=0.35)
ax3.set_aspect("equal", adjustable="box")
for spine in ["top", "right"]:
    ax3.spines[spine].set_visible(False)
plt.tight_layout()
fig3.savefig(OUT_DIR / "fig_model_comparison_scatter.svg", dpi=300)
plt.close()

print("结果图已保存:",
      OUT_DIR / "fig_model_comparison_timeseries.svg",
      OUT_DIR / "fig_model_comparison_metrics.svg",
      OUT_DIR / "fig_model_comparison_scatter.svg")
