import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = Path(r"e:\毕设\data\01_midterm")
OUT_DIR = Path(r"e:\毕设\output\01_midterm")
OUT_DIR.mkdir(parents=True, exist_ok=True)

merged_path = DATA_DIR / "merged_timeseries_world_wheat_1961_2020.csv"

df = pd.read_csv(merged_path)

# 特征：温度 + CO2 + 降水（若有）
feature_cols = [c for c in ["Temp_anomaly", "CO2_ppm", "Precip_mm"] if c in df.columns]
if not feature_cols:
    feature_cols = ["Temp_anomaly", "CO2_ppm"]
X = df[feature_cols]
y = df["Wheat_production"]

# 按时间切训练/测试：前 80% 年份训练，后 20% 测试
n = len(df)
split_idx = int(n * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
years_test = df["Year"].iloc[split_idx:].tolist()

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_s, y_train)

y_pred = model.predict(X_test_s)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# 标准化后的系数；还原到“原始尺度”的等价系数便于解释
coef_original = model.coef_ / scaler.scale_
print("特征列:", feature_cols)

# ---------- 命令行输出 ----------
print("Test MAE:", round(mae, 2))
print("Test RMSE:", round(rmse, 2))
print("Test R2:", round(r2, 4))
print("Coefficients (标准化后) Temp_anomaly, CO2_ppm:", np.round(model.coef_, 4))
print("Coefficients (原始尺度) [Temp_anomaly, CO2_ppm]:", np.round(coef_original, 2))
print("Intercept:", round(model.intercept_, 2))
print("Test years:", years_test)
print("True (million t):", np.round(y_test.values / 1e6, 2))
print("Pred (million t):", np.round(y_pred / 1e6, 2))

# ---------- 报告用：写入文本摘要 ----------
report_lines = [
    "=" * 60,
    "基线模型结果摘要（气候 → 全球小麦产量）",
    "=" * 60,
    "",
    "1. 模型与数据",
    "   - 模型：多元线性回归（特征标准化）",
    "   - 特征：全球温度异常(°C)、大气CO₂(ppm)",
    "   - 目标：全球小麦产量(吨)",
    f"   - 训练期：{df['Year'].iloc[0]}–{df['Year'].iloc[split_idx-1]}（{split_idx} 年）",
    f"   - 测试期：{years_test[0]}–{years_test[-1]}（{len(years_test)} 年）",
    "",
    "2. 测试集性能",
    f"   - MAE（平均绝对误差）: {mae:,.0f} 吨",
    f"   - RMSE（均方根误差）:  {rmse:,.0f} 吨",
    f"   - R²:                  {r2:.4f}",
    "",
    "3. 系数（原始尺度，便于写报告）",
    f"   - 特征: {feature_cols}",
]
for i, c in enumerate(feature_cols):
    report_lines.append(f"   - {c}: 系数约 {coef_original[i]:,.0f}")
report_lines.append(f"   - 截距: {model.intercept_:,.0f}")
report_lines.extend([
    "",
    "4. 测试集逐年对比（百万吨）",
    "   年份    实际    预测",
])
for yr, t, p in zip(years_test, y_test.values / 1e6, y_pred / 1e6):
    report_lines.append(f"   {yr}    {t:6.2f}   {p:6.2f}")
report_lines.extend(["", "=" * 60])

report_path = OUT_DIR / "baseline_results.txt"
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))
print("\n报告摘要已保存:", report_path)

# ---------- 可视化：测试集真实 vs 预测 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 左图：测试期时间序列
ax1 = axes[0]
ax1.plot(years_test, y_test.values / 1e6, "o-", label="Actual", color="#1f77b4", linewidth=2, markersize=6)
ax1.plot(years_test, y_pred / 1e6, "s--", label="Predicted", color="#ff7f0e", linewidth=2, markersize=5)
ax1.set_xlabel("Year")
ax1.set_ylabel("Wheat production (million tonnes)")
ax1.set_title("Test period: Actual vs Predicted")
ax1.legend(loc="best", fontsize=9)
ax1.grid(True, alpha=0.3)

# 右图：散点 预测 vs 实际 + 45°线
ax2 = axes[1]
ax2.scatter(y_test.values / 1e6, y_pred / 1e6, color="#2ca02c", s=60, alpha=0.8, edgecolors="k", linewidths=0.5)
mn = min(y_test.min(), y_pred.min()) / 1e6
mx = max(y_test.max(), y_pred.max()) / 1e6
ax2.plot([mn, mx], [mn, mx], "k--", linewidth=1.5, label="Perfect fit (y=x)")
ax2.set_xlabel("Actual (million tonnes)")
ax2.set_ylabel("Predicted (million tonnes)")
ax2.set_title("Predicted vs Actual")
ax2.legend(loc="best", fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.set_aspect("equal", adjustable="box")

plt.tight_layout()
fig_path = OUT_DIR / "fig_baseline_results.svg"
plt.savefig(fig_path, dpi=300)
plt.close()
print("结果图已保存:", fig_path)