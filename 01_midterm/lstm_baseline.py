# -*- coding: utf-8 -*-
"""
LSTM 基线：用过去若干年的气候序列预测当年小麦产量（任务书中的 LSTM）
- 做法1：预测绝对产量，并与 Naive 基线（去年产量=今年预测）对比
- 做法2：预测产量异常（去线性趋势），看能否抓住年际波动
"""
import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression as SkLR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_DIR = Path(r"e:\毕设\data\01_midterm")
OUT_DIR = Path(r"e:\毕设\output\01_midterm")
OUT_DIR.mkdir(parents=True, exist_ok=True)

merged_path = DATA_DIR / "merged_timeseries_world_wheat_1961_2020.csv"
df = pd.read_csv(merged_path)

feature_names = [c for c in ["Temp_anomaly", "CO2_ppm", "Precip_mm"] if c in df.columns]
if not feature_names:
    feature_names = ["Temp_anomaly", "CO2_ppm"]
target_name = "Wheat_production"
seq_len = 5

X_raw = df[feature_names].values
y_raw = df[target_name].values.flatten()

# 标准化特征
scaler_x = StandardScaler()
X_s = scaler_x.fit_transform(X_raw)

# 构造序列
X_seq = np.array([X_s[i - seq_len:i] for i in range(seq_len, len(X_s))])
years_seq = df["Year"].iloc[seq_len:].tolist()

n = len(X_seq)
split_idx = int(n * 0.8)
X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
years_test = years_seq[split_idx:]

# 尝试导入 Keras/TF
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    HAS_KERAS = True
except Exception as e:
    HAS_KERAS = False
    print("未检测到 TensorFlow/Keras:", e)

if not HAS_KERAS:
    print("请安装 TensorFlow 后重试。")
else:
    import matplotlib.pyplot as plt
    plt.rcParams["font.size"] = 11

    # ========== 做法1：预测绝对产量 + Naive 基线 ==========
    y_level = y_raw[seq_len:]
    scaler_y = StandardScaler()
    y_s = scaler_y.fit_transform(y_level.reshape(-1, 1))
    y_train_l, y_test_l = y_s[:split_idx], y_s[split_idx:]
    y_train_orig = y_level[:split_idx]
    y_test_orig = y_level[split_idx:]

    model_level = keras.Sequential([
        layers.LSTM(32, input_shape=(seq_len, len(feature_names)), activation="tanh"),
        layers.Dense(1),
    ])
    model_level.compile(optimizer="adam", loss="mse", metrics=["mae"])
    model_level.fit(X_train, y_train_l, epochs=80, batch_size=8, validation_split=0.15, verbose=0)

    y_pred_s = model_level.predict(X_test, verbose=0)
    y_pred_level = scaler_y.inverse_transform(y_pred_s).flatten()

    # Naive 基线：预测今年 = 去年实际产量
    last_train_actual = y_level[split_idx - 1]
    naive_level = np.concatenate([[last_train_actual], y_test_orig[:-1]])

    mae_lstm = mean_absolute_error(y_test_orig, y_pred_level)
    mae_naive = mean_absolute_error(y_test_orig, naive_level)
    rmse_lstm = np.sqrt(mean_squared_error(y_test_orig, y_pred_level))
    rmse_naive = np.sqrt(mean_squared_error(y_test_orig, naive_level))
    r2_lstm = r2_score(y_test_orig, y_pred_level)
    r2_naive = r2_score(y_test_orig, naive_level)

    print("\n【做法1】绝对产量预测 — LSTM vs Naive（去年=今年）")
    print("LSTM  Test MAE: {}  RMSE: {}  R2: {}".format(round(mae_lstm, 2), round(rmse_lstm, 2), round(r2_lstm, 4)))
    print("Naive Test MAE: {}  RMSE: {}  R2: {}".format(round(mae_naive, 2), round(rmse_naive, 2), round(r2_naive, 4)))

    # 图1：Actual vs LSTM vs Naive（绝对产量）
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(years_test, y_test_orig / 1e6, "o-", color="#111", linewidth=2, markersize=7, label="Actual")
    ax1.plot(years_test, y_pred_level / 1e6, "s--", color="#d62728", linewidth=1.5, markersize=5, label="LSTM")
    ax1.plot(years_test, naive_level / 1e6, "^-.", color="#9467bd", linewidth=1.5, markersize=5, label="Naive (last year)")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Wheat production (million tonnes)")
    ax1.set_title("Test period: Actual vs LSTM vs Naive baseline (predict this year = last year)")
    ax1.legend(loc="best", fontsize=10)
    ax1.grid(True, alpha=0.35)
    for spine in ["top", "right"]:
        ax1.spines[spine].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_lstm_with_naive.svg", dpi=300)
    plt.close()
    print("已保存:", OUT_DIR / "fig_lstm_with_naive.svg")

    # ========== 做法2：预测产量异常（去线性趋势） ==========
    # 全序列线性趋势
    t = np.arange(len(y_raw)).reshape(-1, 1)
    trend_model = SkLR().fit(t, y_raw)
    trend = trend_model.predict(t)
    y_anomaly_raw = y_raw - trend
    y_anomaly = y_anomaly_raw[seq_len:]

    scaler_ya = StandardScaler()
    y_anomaly_s = scaler_ya.fit_transform(y_anomaly.reshape(-1, 1))
    y_train_a = y_anomaly_s[:split_idx]
    y_test_a = y_anomaly_s[split_idx:]
    y_test_anomaly_orig = y_anomaly[split_idx:]

    model_anomaly = keras.Sequential([
        layers.LSTM(32, input_shape=(seq_len, len(feature_names)), activation="tanh"),
        layers.Dense(1),
    ])
    model_anomaly.compile(optimizer="adam", loss="mse", metrics=["mae"])
    model_anomaly.fit(X_train, y_train_a, epochs=80, batch_size=8, validation_split=0.15, verbose=0)

    y_pred_anomaly_s = model_anomaly.predict(X_test, verbose=0)
    y_pred_anomaly = scaler_ya.inverse_transform(y_pred_anomaly_s).flatten()

    # Naive 异常基线：预测今年异常 = 0（即预测=趋势值）
    naive_anomaly = np.zeros_like(y_test_anomaly_orig)

    mae_a_lstm = mean_absolute_error(y_test_anomaly_orig, y_pred_anomaly)
    mae_a_naive = mean_absolute_error(y_test_anomaly_orig, naive_anomaly)
    r2_a_lstm = r2_score(y_test_anomaly_orig, y_pred_anomaly)

    print("\n【做法2】产量异常预测（去趋势）— LSTM vs Naive(异常=0)")
    print("LSTM  Test MAE(异常): {}  R2: {}".format(round(mae_a_lstm, 2), round(r2_a_lstm, 4)))
    print("Naive Test MAE(异常): {}  (R2=0)".format(round(mae_a_naive, 2)))

    # 图2：实际异常 vs LSTM 预测异常
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ax2.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax2.plot(years_test, y_test_anomaly_orig / 1e6, "o-", color="#111", linewidth=2, markersize=7, label="Actual anomaly")
    ax2.plot(years_test, y_pred_anomaly / 1e6, "s--", color="#d62728", linewidth=1.5, markersize=5, label="LSTM pred anomaly")
    ax2.plot(years_test, naive_anomaly / 1e6, "^-.", color="#9467bd", linewidth=1, label="Naive (anomaly=0)")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Production anomaly (million tonnes, relative to linear trend)")
    ax2.set_title("Test period: Actual vs LSTM — predicting anomaly (detrended)")
    ax2.legend(loc="best", fontsize=10)
    ax2.grid(True, alpha=0.35)
    for spine in ["top", "right"]:
        ax2.spines[spine].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_lstm_anomaly.svg", dpi=300)
    plt.close()
    print("已保存:", OUT_DIR / "fig_lstm_anomaly.svg")

    # 报告摘要
    report_lines = [
        "=" * 55,
        "LSTM 结果（含 Naive 基线 + 异常预测）",
        "=" * 55,
        "",
        "做法1 — 绝对产量：LSTM vs Naive(今年=去年)",
        "  LSTM  MAE: {}  RMSE: {}  R²: {}".format(round(mae_lstm, 2), round(rmse_lstm, 2), round(r2_lstm, 4)),
        "  Naive MAE: {}  RMSE: {}  R²: {}".format(round(mae_naive, 2), round(rmse_naive, 2), round(r2_naive, 4)),
        "",
        "做法2 — 产量异常（去线性趋势）：LSTM vs Naive(异常=0)",
        "  LSTM  MAE(异常): {}  R²: {}".format(round(mae_a_lstm, 2), round(r2_a_lstm, 4)),
        "  Naive MAE(异常): {}".format(round(mae_a_naive, 2)),
        "",
        "=" * 55,
    ]
    with open(OUT_DIR / "lstm_results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print("\n报告已保存:", OUT_DIR / "lstm_results.txt")
