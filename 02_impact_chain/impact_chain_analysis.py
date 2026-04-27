import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import json
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path(r"e:\毕设\data\02_impact_chain")
OUT_DIR = Path(r"e:\毕设\output\02_impact_chain")
# 社会层（洪涝压力 / 人口暴露 / 经济损失 proxy）图表与情景子表单独存放
SOCIO_OUT_DIR = Path(r"e:\毕设\output\03_societal_layer")
OUT_DIR.mkdir(exist_ok=True)
SOCIO_OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = DATA_DIR / "impact_chain_timeseries_1961_2020.csv"
REPORT_PATH = OUT_DIR / "impact_chain_results.txt"
CONFIG_PATH = DATA_DIR / "impact_chain_config.json"


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg


def fit_linear(x: pd.DataFrame, y: pd.Series) -> tuple[LinearRegression, np.ndarray, float]:
    model = LinearRegression()
    model.fit(x, y)
    pred = model.predict(x)
    return model, pred, r2_score(y, pred)


def zscore_with_ref(s: pd.Series, ref_mean: float, ref_std: float) -> pd.Series:
    # 用历史均值/方差做标准化，确保未来情景和历史可直接比较。
    if ref_std == 0 or np.isnan(ref_std):
        return s * 0.0
    return (s - ref_mean) / ref_std


def fit_predict_split(
    df: pd.DataFrame, x_cols: list[str], y_col: str, split_idx: int
) -> tuple[float, float, np.ndarray]:
    """在时间切分下做单段验证，返回测试 R²、RMSE 和测试预测值。"""
    tr = df.iloc[:split_idx]
    te = df.iloc[split_idx:]
    mdl = LinearRegression()
    mdl.fit(tr[x_cols], tr[y_col])
    pred = mdl.predict(te[x_cols])
    r2 = r2_score(te[y_col], pred)
    rmse = float(np.sqrt(mean_squared_error(te[y_col], pred)))
    return r2, rmse, pred


def evaluate_tscv(model, x: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> tuple[float, float]:
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for tr_idx, te_idx in tscv.split(x):
        x_tr, x_te = x.iloc[tr_idx], x.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
        model.fit(x_tr, y_tr)
        pred = model.predict(x_te)
        scores.append(r2_score(y_te, pred))
    return float(np.mean(scores)), float(np.std(scores))


def main() -> None:
    cfg = load_config()
    weights = cfg.get("severity_weights", {})
    W_CO2 = float(weights.get("CO2", 0.20))
    W_TEMP = float(weights.get("Temp", 0.20))
    W_GLACIER = float(weights.get("GlacierLoss", 0.26))
    W_SEA = float(weights.get("SeaLevel", 0.12))
    W_EXPOSURE = float(weights.get("Exposure", 0.14))
    W_DAMAGE = float(weights.get("Damage", 0.08))

    df = pd.read_csv(DATA_PATH).sort_values("Year").reset_index(drop=True)

    # ---------- 链条回归 ----------
    # 这三步分别拟合 impact chain 的关键关系：
    # 1) CO2 -> Temp
    # 2) Temp + CO2 -> GlacierLoss
    # 3) GlacierLoss + Temp -> SeaLevel
    # 这里使用线性模型，是为了可解释性（系数可直接解释方向和强度）。
    m1, p1, r2_1 = fit_linear(df[["CO2_ppm"]], df["Temp_anomaly"])
    m2, p2, r2_2 = fit_linear(df[["Temp_anomaly", "CO2_ppm"]], df["Glacier_loss_intensity_mwe"])
    m_sl, p_sl, r2_sl = fit_linear(df[["Glacier_loss_intensity_mwe", "Temp_anomaly"]], df["Sea_level_mm"])

    y_target = "Wheat_production"
    x_cols = ["Glacier_loss_intensity_mwe", "Temp_anomaly", "CO2_ppm"]
    if "Precip_mm" in df.columns:
        x_cols.append("Precip_mm")

    m3, p3, r2_3 = fit_linear(df[x_cols], df[y_target])
    mae_3 = mean_absolute_error(df[y_target], p3)
    rmse_3 = np.sqrt(mean_squared_error(df[y_target], p3))

    # ---------- 时间切分做稳健性检查 ----------
    split_idx = int(len(df) * 0.8)
    train, test = df.iloc[:split_idx], df.iloc[split_idx:]
    rf = RandomForestRegressor(n_estimators=300, random_state=42, max_depth=5)
    rf.fit(train[x_cols], train[y_target])
    test_pred = rf.predict(test[x_cols])
    rf_r2 = r2_score(test[y_target], test_pred)
    rf_rmse = np.sqrt(mean_squared_error(test[y_target], test_pred))

    # ---------- 图1：链条趋势 ----------
    fig1, ax1 = plt.subplots(figsize=(11, 5))
    ax1.plot(df["Year"], df["z_CO2"], label="CO2 (z-score)", linewidth=2)
    ax1.plot(df["Year"], df["z_Temp"], label="Temp anomaly (z-score)", linewidth=2)
    ax1.plot(df["Year"], df["z_GlacierLoss"], label="Glacier loss intensity (z-score)", linewidth=2)
    ax1.plot(df["Year"], df["z_SeaLevel"], label="Sea level (z-score)", linewidth=2)
    if "z_Exposure" in df.columns:
        ax1.plot(df["Year"], df["z_Exposure"], label="Exposure (z-score)", linewidth=1.8, linestyle=":")
    ax1.plot(df["Year"], df["Severity_index"], label="Severity index", linewidth=2.4, color="#111111")
    ax1.set_title("Impact chain trend (normalized)")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Normalized value")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", fontsize=9)
    plt.tight_layout()
    fig1.savefig(OUT_DIR / "fig_impact_chain_trends.svg", dpi=300)
    plt.close(fig1)

    # ---------- 热力图 1：Pearson 相关矩阵（哪些变量同向/反向，一眼可见）----------
    corr_cols = [
        "CO2_ppm",
        "Temp_anomaly",
        "Glacier_loss_intensity_mwe",
        "Sea_level_mm",
        "Flood_coastal_pressure_mm",
        "Population",
        "Wheat_production",
        "z_Exposure",
        "z_Damage",
        "Severity_index",
    ]
    corr_cols = [c for c in corr_cols if c in df.columns]
    if len(corr_cols) >= 3:
        corr = df[corr_cols].corr()
        n = len(corr.columns)
        fig_hm, ax_hm = plt.subplots(figsize=(max(8, n * 0.7), max(7, n * 0.65)))
        im = ax_hm.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax_hm.set_xticks(np.arange(n))
        ax_hm.set_yticks(np.arange(n))
        short_labels = [c.replace("_", "\n") for c in corr.columns]
        ax_hm.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8)
        ax_hm.set_yticklabels(corr.columns, fontsize=8)
        for i in range(n):
            for j in range(n):
                ax_hm.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", color="black", fontsize=7)
        plt.colorbar(im, ax=ax_hm, fraction=0.046, label="Pearson r")
        ax_hm.set_title("Correlation heatmap (impact chain + societal proxies)")
        plt.tight_layout()
        fig_hm.savefig(OUT_DIR / "fig_impact_chain_correlation_heatmap.svg", dpi=300, bbox_inches="tight")
        plt.close(fig_hm)

    # ---------- 热力图 2：年份 × 标准化指标（看随时间“一起变红/变蓝”的模式）----------
    hmap_cols = [
        "z_CO2",
        "z_Temp",
        "z_GlacierLoss",
        "z_SeaLevel",
        "z_Flood_pressure",
        "z_Population",
        "z_Exposure",
        "z_Damage",
        "Severity_index",
    ]
    hmap_cols = [c for c in hmap_cols if c in df.columns]
    if hmap_cols:
        Z = df[hmap_cols].values.T
        ny = Z.shape[1]
        fig_y, ax_y = plt.subplots(figsize=(min(16, max(10, ny * 0.22)), max(4.5, 0.45 * len(hmap_cols))))
        im2 = ax_y.imshow(
            Z, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5, interpolation="nearest"
        )
        ax_y.set_yticks(np.arange(len(hmap_cols)))
        ax_y.set_yticklabels(hmap_cols, fontsize=9)
        years_arr = df["Year"].values.astype(int)
        step = max(1, ny // 15)
        xt = np.arange(0, ny, step)
        ax_y.set_xticks(xt)
        ax_y.set_xticklabels(years_arr[xt], rotation=45, ha="right")
        ax_y.set_xlabel("Year")
        plt.colorbar(im2, ax=ax_y, fraction=0.03, label="z-score")
        ax_y.set_title("Year × standardized indicators (heatmap)")
        plt.tight_layout()
        fig_y.savefig(OUT_DIR / "fig_impact_chain_year_feature_heatmap.svg", dpi=300, bbox_inches="tight")
        plt.close(fig_y)

    # ---------- 图2：链式关系散点 ----------
    fig2, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].scatter(df["CO2_ppm"], df["Temp_anomaly"], s=30, alpha=0.8)
    axes[0].plot(df["CO2_ppm"], p1, color="red", linewidth=1.8)
    axes[0].set_title(f"CO2 -> Temp (R²={r2_1:.2f})")
    axes[0].set_xlabel("CO2 (ppm)")
    axes[0].set_ylabel("Temp anomaly")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(df["Temp_anomaly"], df["Glacier_loss_intensity_mwe"], s=30, alpha=0.8)
    temp_sorted = np.argsort(df["Temp_anomaly"].values)
    axes[1].plot(
        df["Temp_anomaly"].values[temp_sorted],
        p2[temp_sorted],
        color="red",
        linewidth=1.8,
    )
    axes[1].set_title(f"Temp+CO2 -> Glacier loss (R²={r2_2:.2f})")
    axes[1].set_xlabel("Temp anomaly")
    axes[1].set_ylabel("Glacier loss intensity")
    axes[1].grid(True, alpha=0.3)

    axes[2].scatter(df["Glacier_loss_intensity_mwe"], df["Sea_level_mm"], s=30, alpha=0.8)
    glac_sorted = np.argsort(df["Glacier_loss_intensity_mwe"].values)
    axes[2].plot(
        df["Glacier_loss_intensity_mwe"].values[glac_sorted],
        p_sl[glac_sorted],
        color="red",
        linewidth=1.8,
    )
    axes[2].set_title(f"Glacier loss -> Sea level (R²={r2_sl:.2f})")
    axes[2].set_xlabel("Glacier loss intensity")
    axes[2].set_ylabel("Sea level (mm)")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    fig2.savefig(OUT_DIR / "fig_impact_chain_relationships.svg", dpi=300)
    plt.close(fig2)

    # ---------- 图3：RF 特征重要性 ----------
    fi = pd.Series(rf.feature_importances_, index=x_cols).sort_values(ascending=False)
    fig3, ax3 = plt.subplots(figsize=(7, 4))
    ax3.bar(fi.index, fi.values, color="#4e79a7")
    ax3.set_title("Random Forest feature importance (test split check)")
    ax3.set_ylabel("Importance")
    ax3.tick_params(axis="x", rotation=20)
    ax3.grid(True, alpha=0.25, axis="y")
    plt.tight_layout()
    fig3.savefig(OUT_DIR / "fig_impact_chain_feature_importance.svg", dpi=300)
    plt.close(fig3)

    # ---------- 图4：情景模拟（低/中/高排放） ----------
    # 情景模拟的核心目标：
    # 把“未来不确定性”变成几条可计算路径，并比较 Severity 分化。
    last_year = int(df["Year"].max())
    future_years = np.arange(last_year + 1, 2051)
    last_co2 = float(df["CO2_ppm"].iloc[-1])

    # 这是最关键的“情景参数”：
    # 数值表示“每年 CO2 增长多少 ppm”。
    # 你后续只需改这里，就能生成新的低/中/高情景。
    # - Low emission: 减排较强，CO2 增速较低
    # - Medium emission: 中性路径
    # - High emission: 高排放路径，CO2 增速较高
    scenario_growth = cfg.get(
        "scenario_growth_ppm_per_year",
        {"Low emission": 0.8, "Medium emission": 1.8, "High emission": 2.8},
    )

    hist_mean = {
        "CO2": float(df["CO2_ppm"].mean()),
        "Temp": float(df["Temp_anomaly"].mean()),
        "Glacier": float(df["Glacier_loss_intensity_mwe"].mean()),
        "Sea": float(df["Sea_level_mm"].mean()),
    }
    hist_std = {
        "CO2": float(df["CO2_ppm"].std(ddof=0)),
        "Temp": float(df["Temp_anomaly"].std(ddof=0)),
        "Glacier": float(df["Glacier_loss_intensity_mwe"].std(ddof=0)),
        "Sea": float(df["Sea_level_mm"].std(ddof=0)),
    }
    sl_baseline = float(df["Sea_level_mm"].iloc[0])
    hist_mean_flood = float(df["Flood_coastal_pressure_mm"].mean())
    hist_std_flood = float(df["Flood_coastal_pressure_mm"].std(ddof=0)) or 1.0
    hist_mean_pop = float(df["Population"].mean())
    hist_std_pop = float(df["Population"].std(ddof=0)) or 1.0
    hist_mean_exp_raw = float(df["Exposure_proxy_raw"].mean())
    hist_std_exp_raw = float(df["Exposure_proxy_raw"].std(ddof=0)) or 1.0
    hist_mean_dmg_raw = float(df["Economic_damage_proxy_raw"].mean())
    hist_std_dmg_raw = float(df["Economic_damage_proxy_raw"].std(ddof=0)) or 1.0

    # 人口、GDP：用历史线性趋势外推至情景年（示意，非人口学预测）
    pop_lr = LinearRegression().fit(df[["Year"]], df["Population"])
    gdp_lr = LinearRegression().fit(df[["Year"]], df["GDP_usd"])

    all_scenarios = []
    for name, growth in scenario_growth.items():
        # Step A: 先根据情景参数生成未来 CO2 路径
        co2_vals = last_co2 + growth * np.arange(1, len(future_years) + 1)
        # Step B: 把 CO2 输入第一段模型，得到温度路径
        temp_vals = m1.intercept_ + m1.coef_[0] * co2_vals
        # Step C: 把温度+CO2 输入第二段模型，得到冰川损失路径
        glacier_vals = m2.intercept_ + m2.coef_[0] * temp_vals + m2.coef_[1] * co2_vals
        # Step D: 把冰川损失+温度输入第三段模型，得到海平面路径
        sea_vals = m_sl.intercept_ + m_sl.coef_[0] * glacier_vals + m_sl.coef_[1] * temp_vals

        fy = pd.DataFrame({"Year": future_years})
        pop_vals = pop_lr.predict(fy).flatten()
        gdp_vals = gdp_lr.predict(fy).flatten()
        pop_vals = np.maximum(pop_vals, 1.0)
        gdp_vals = np.maximum(gdp_vals, 1.0)

        flood_mm = np.maximum(0.0, sea_vals - sl_baseline)
        z_flood = (flood_mm - hist_mean_flood) / hist_std_flood
        z_pop = (pop_vals - hist_mean_pop) / hist_std_pop
        exp_raw = z_flood * z_pop
        z_exp = (exp_raw - hist_mean_exp_raw) / hist_std_exp_raw
        convex = np.power(flood_mm + 1.0, 1.25)
        dmg_raw = gdp_vals * convex / 1e12
        z_dmg = (dmg_raw - hist_mean_dmg_raw) / hist_std_dmg_raw

        dff = pd.DataFrame(
            {
                "Year": future_years,
                "Scenario": name,
                "CO2_ppm": co2_vals,
                "Temp_anomaly": temp_vals,
                "Glacier_loss_intensity_mwe": glacier_vals,
                "Sea_level_mm": sea_vals,
                "Population": pop_vals,
                "GDP_usd": gdp_vals,
                "Flood_coastal_pressure_mm": flood_mm,
                "Exposure_proxy_raw": exp_raw,
                "Economic_damage_proxy_raw": dmg_raw,
            }
        )
        dff["z_CO2"] = zscore_with_ref(dff["CO2_ppm"], hist_mean["CO2"], hist_std["CO2"])
        dff["z_Temp"] = zscore_with_ref(dff["Temp_anomaly"], hist_mean["Temp"], hist_std["Temp"])
        dff["z_GlacierLoss"] = zscore_with_ref(
            dff["Glacier_loss_intensity_mwe"], hist_mean["Glacier"], hist_std["Glacier"]
        )
        dff["z_SeaLevel"] = zscore_with_ref(dff["Sea_level_mm"], hist_mean["Sea"], hist_std["Sea"])
        dff["z_Flood_pressure"] = z_flood
        dff["z_Population"] = z_pop
        dff["z_Exposure"] = z_exp
        dff["z_Damage"] = z_dmg
        # Severity：气候链 + 洪涝压力/人口暴露/经济损失 proxy
        dff["Severity_index"] = (
            W_CO2 * dff["z_CO2"]
            + W_TEMP * dff["z_Temp"]
            + W_GLACIER * dff["z_GlacierLoss"]
            + W_SEA * dff["z_SeaLevel"]
            + W_EXPOSURE * dff["z_Exposure"]
            + W_DAMAGE * dff["z_Damage"]
        )
        all_scenarios.append(dff)

    scenario_df = pd.concat(all_scenarios, ignore_index=True)
    scenario_df.to_csv(OUT_DIR / "impact_chain_scenarios_2021_2050.csv", index=False, encoding="utf-8")
    soc_scenario_cols = [
        c
        for c in [
            "Year",
            "Scenario",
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
        if c in scenario_df.columns
    ]
    scenario_df[soc_scenario_cols].to_csv(
        SOCIO_OUT_DIR / "scenarios_societal_columns_2021_2050.csv",
        index=False,
        encoding="utf-8",
    )

    fig4, ax4 = plt.subplots(figsize=(10, 5))
    for name, g in scenario_df.groupby("Scenario"):
        ax4.plot(g["Year"], g["Severity_index"], linewidth=2.2, label=name)
    ax4.set_title("Severity index under emission scenarios (2021-2050)")
    ax4.set_xlabel("Year")
    ax4.set_ylabel("Severity index")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="best")
    plt.tight_layout()
    fig4.savefig(OUT_DIR / "fig_impact_chain_scenarios_severity.svg", dpi=300)
    plt.close(fig4)

    # 社会层示意：历史洪涝压力、暴露、人口
    fig_soc, ax_a = plt.subplots(figsize=(10, 4))
    ax_b = ax_a.twinx()
    ax_a.plot(df["Year"], df["Flood_coastal_pressure_mm"], color="#4e79a7", linewidth=2, label="Flood pressure (mm)")
    ax_a.set_ylabel("Flood coastal pressure (mm vs start year)")
    ax_b.plot(df["Year"], df["Population"] / 1e9, color="#e15759", linewidth=2, label="Population (bn)")
    ax_b.set_ylabel("World population (billions)")
    ax_a.set_xlabel("Year")
    ax_a.set_title("Sea-level-driven flood pressure proxy vs world population")
    ax_a.grid(True, alpha=0.3)
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_b.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
    plt.tight_layout()
    fig_soc.savefig(SOCIO_OUT_DIR / "fig_flood_population_exposure.svg", dpi=300)
    plt.close(fig_soc)

    # ---------- Impact chain 验证 ----------
    # 1) 单段时间外验证（避免只看全样本拟合）
    r2_ct, rmse_ct, pred_ct = fit_predict_split(df, ["CO2_ppm"], "Temp_anomaly", split_idx)
    r2_tg, rmse_tg, pred_tg = fit_predict_split(
        df, ["Temp_anomaly", "CO2_ppm"], "Glacier_loss_intensity_mwe", split_idx
    )
    r2_gs, rmse_gs, pred_gs = fit_predict_split(
        df, ["Glacier_loss_intensity_mwe", "Temp_anomaly"], "Sea_level_mm", split_idx
    )

    # 2) 方向一致性验证（是否符合链条物理直觉）
    direction_checks = {
        "CO2 -> Temp (coef > 0)": bool(m1.coef_[0] > 0),
        "Temp -> GlacierLoss (coef > 0)": bool(m2.coef_[0] > 0),
        "GlacierLoss -> SeaLevel (coef > 0)": bool(m_sl.coef_[0] > 0),
    }

    # 3) 情景排序验证（高排放应高于中排放，应高于低排放）
    sev_2050 = scenario_df[scenario_df["Year"] == 2050].set_index("Scenario")["Severity_index"]
    scenario_order_ok = bool(
        sev_2050["High emission"] > sev_2050["Medium emission"] > sev_2050["Low emission"]
    )

    # 4) R²提升实验（不影响主结果）：原始 vs 差分，OLS/Ridge/ElasticNet
    exp_records = []
    y_full = df["Glacier_loss_intensity_mwe"].copy()
    x_full = df[["Temp_anomaly", "CO2_ppm"]].copy()

    # 原始版本
    models_raw = {
        "OLS_raw": LinearRegression(),
        "Ridge_raw": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=3.0))]),
        "ElasticNet_raw": Pipeline(
            [("scaler", StandardScaler()), ("model", ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=10000))]
        ),
    }
    for name, mdl in models_raw.items():
        mean_r2, std_r2 = evaluate_tscv(mdl, x_full, y_full, n_splits=5)
        exp_records.append({"experiment": name, "mean_r2": mean_r2, "std_r2": std_r2, "rows": len(x_full)})

    # 差分版本：用变化量降低非平稳性
    ddf = df[["Temp_anomaly", "CO2_ppm", "Glacier_loss_intensity_mwe"]].copy()
    ddf["dTemp"] = ddf["Temp_anomaly"].diff()
    ddf["dCO2"] = ddf["CO2_ppm"].diff()
    ddf["dGlacier"] = ddf["Glacier_loss_intensity_mwe"].diff()
    ddf = ddf.dropna().reset_index(drop=True)
    x_diff = ddf[["dTemp", "dCO2"]]
    y_diff = ddf["dGlacier"]

    models_diff = {
        "OLS_diff": LinearRegression(),
        "Ridge_diff": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=3.0))]),
        "ElasticNet_diff": Pipeline(
            [("scaler", StandardScaler()), ("model", ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=10000))]
        ),
    }
    for name, mdl in models_diff.items():
        mean_r2, std_r2 = evaluate_tscv(mdl, x_diff, y_diff, n_splits=5)
        exp_records.append({"experiment": name, "mean_r2": mean_r2, "std_r2": std_r2, "rows": len(x_diff)})

    exp_df = pd.DataFrame(exp_records).sort_values("mean_r2", ascending=False).reset_index(drop=True)
    exp_df.to_csv(OUT_DIR / "r2_improvement_experiments.csv", index=False, encoding="utf-8")

    fig_exp, ax_exp = plt.subplots(figsize=(8, 4))
    ax_exp.bar(exp_df["experiment"], exp_df["mean_r2"], color="#76b7b2", edgecolor="black", linewidth=0.5)
    ax_exp.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax_exp.set_title("R² improvement experiments (TimeSeriesSplit mean R²)")
    ax_exp.set_ylabel("Mean R²")
    ax_exp.tick_params(axis="x", rotation=20)
    ax_exp.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig_exp.savefig(OUT_DIR / "fig_r2_improvement_experiments.svg", dpi=300)
    plt.close(fig_exp)

    # 图5：三段链条的时间外验证散点
    fig5, axv = plt.subplots(1, 3, figsize=(14, 4))
    te = df.iloc[split_idx:]
    axv[0].scatter(te["Temp_anomaly"], pred_ct, s=28, alpha=0.8)
    mn0 = min(te["Temp_anomaly"].min(), pred_ct.min())
    mx0 = max(te["Temp_anomaly"].max(), pred_ct.max())
    axv[0].plot([mn0, mx0], [mn0, mx0], "k--", linewidth=1.2)
    axv[0].set_title(f"CO2->Temp test (R²={r2_ct:.2f})")
    axv[0].set_xlabel("Actual Temp")
    axv[0].set_ylabel("Pred Temp")
    axv[0].grid(True, alpha=0.3)

    axv[1].scatter(te["Glacier_loss_intensity_mwe"], pred_tg, s=28, alpha=0.8)
    mn1 = min(te["Glacier_loss_intensity_mwe"].min(), pred_tg.min())
    mx1 = max(te["Glacier_loss_intensity_mwe"].max(), pred_tg.max())
    axv[1].plot([mn1, mx1], [mn1, mx1], "k--", linewidth=1.2)
    axv[1].set_title(f"Temp+CO2->Glacier test (R²={r2_tg:.2f})")
    axv[1].set_xlabel("Actual GlacierLoss")
    axv[1].set_ylabel("Pred GlacierLoss")
    axv[1].grid(True, alpha=0.3)

    axv[2].scatter(te["Sea_level_mm"], pred_gs, s=28, alpha=0.8)
    mn2 = min(te["Sea_level_mm"].min(), pred_gs.min())
    mx2 = max(te["Sea_level_mm"].max(), pred_gs.max())
    axv[2].plot([mn2, mx2], [mn2, mx2], "k--", linewidth=1.2)
    axv[2].set_title(f"Glacier+Temp->Sea test (R²={r2_gs:.2f})")
    axv[2].set_xlabel("Actual Sea level (mm)")
    axv[2].set_ylabel("Pred Sea level (mm)")
    axv[2].grid(True, alpha=0.3)
    plt.tight_layout()
    fig5.savefig(OUT_DIR / "fig_impact_chain_validation.svg", dpi=300)
    plt.close(fig5)

    # ---------- 文本报告 ----------
    coef_temp = float(m2.coef_[0])
    coef_co2 = float(m2.coef_[1])

    lines = [
        "=" * 64,
        "Impact Chain Analysis Results",
        "=" * 64,
        "",
        f"Data rows: {len(df)} | Year range: {df['Year'].min()}-{df['Year'].max()}",
        "",
        "[1] Chain regression",
        f"CO2 -> Temp: R²={r2_1:.4f}, coef_CO2={m1.coef_[0]:.6f}",
        f"Temp+CO2 -> GlacierLoss: R²={r2_2:.4f}, coef_Temp={coef_temp:.6f}, coef_CO2={coef_co2:.6f}",
        f"GlacierLoss+Temp -> SeaLevel(mm): R²={r2_sl:.4f}, coefs=[{m_sl.coef_[0]:.6f}, {m_sl.coef_[1]:.6f}]",
        f"{'+'.join(x_cols)} -> Wheat: R²={r2_3:.4f}, MAE={mae_3:,.0f}, RMSE={rmse_3:,.0f}",
        "",
        "[2] Time-split validation (RandomForest on Wheat)",
        f"Train years: {train['Year'].min()}-{train['Year'].max()}",
        f"Test years:  {test['Year'].min()}-{test['Year'].max()}",
        f"Test R²={rf_r2:.4f}, Test RMSE={rf_rmse:,.0f}",
        "",
        "[2b] Chain validation (time-split on each link)",
        f"CO2 -> Temp: test R²={r2_ct:.4f}, test RMSE={rmse_ct:.4f}",
        f"Temp+CO2 -> GlacierLoss: test R²={r2_tg:.4f}, test RMSE={rmse_tg:.4f}",
        f"GlacierLoss+Temp -> SeaLevel: test R²={r2_gs:.4f}, test RMSE={rmse_gs:.4f}",
        "Direction checks: " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in direction_checks.items()),
        f"Scenario ranking check (2050, High>Medium>Low): {'PASS' if scenario_order_ok else 'FAIL'}",
        "",
        "[2c] R² improvement experiments (for Temp/CO2 -> GlacierLoss)",
        f"Best experiment: {exp_df.iloc[0]['experiment']} | mean R²={exp_df.iloc[0]['mean_r2']:.4f} | std={exp_df.iloc[0]['std_r2']:.4f}",
        "Details saved to r2_improvement_experiments.csv",
        "",
        "[3] Output figures",
        "- fig_impact_chain_trends.svg",
        "- fig_impact_chain_correlation_heatmap.svg",
        "- fig_impact_chain_year_feature_heatmap.svg",
        "- fig_impact_chain_relationships.svg",
        "- fig_impact_chain_feature_importance.svg",
        "- fig_impact_chain_scenarios_severity.svg",
        "- output/03_societal_layer/fig_flood_population_exposure.svg",
        "- fig_impact_chain_validation.svg",
        "- fig_r2_improvement_experiments.svg",
        "- impact_chain_scenarios_2021_2050.csv",
        "- r2_improvement_experiments.csv",
        "",
        "[4] Scenario setup",
        "Low/Medium/High annual CO2 growth: "
        + " / ".join(str(scenario_growth[k]) for k in ["Low emission", "Medium emission", "High emission"])
        + " ppm per year",
        "Sea level uses real historical dataset merged by year (not proxy).",
        "",
        "[5] Societal proxies (illustrative, not high-res flood mapping)",
        "Flood_coastal_pressure_mm = max(0, Sea_level_mm - Sea_level at first year in series).",
        "Exposure: z(Flood_pressure) * z(Population), then z-scored vs history.",
        "Damage proxy: GDP * (Flood_pressure+1)^1.25 / 1e12, then z-scored.",
        "Population/GDP in scenarios: linear extrapolation from historical trend.",
        "Data: datasets/population + datasets/gdp (World Bank via DataHub).",
        "",
        "Societal outputs folder: output/03_societal_layer/",
        "- fig_flood_population_exposure.svg",
        "- scenarios_societal_columns_2021_2050.csv",
        "Societal data folder: data/03_societal_layer/",
        "- world_socio_indicators.csv",
        "- societal_indicators_merged_1961_2020.csv (from build_impact_chain_dataset)",
        "=" * 64,
    ]

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved report: {REPORT_PATH}")
    print("Saved figures to output folder.")


if __name__ == "__main__":
    main()
