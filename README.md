# 毕设项目说明

本项目分为两个阶段：中期模型对比（`01_midterm`）和后期可解释气候影响链系统（`02_impact_chain` + `03_societal_layer`）。

## 目录结构

- `01_midterm/`：中期阶段脚本与文档（LR/RF/GBM/LSTM）
- `02_impact_chain/`：影响链主分析脚本（构建主表、建模、验证、情景）
- `03_societal_layer/`：社会层脚本（人口/GDP 下载）
- `data/01_midterm/`：中期阶段原始与中间数据（温度、CO2、降水、小麦与合并主表）
- `data/02_impact_chain/`：影响链主数据与配置文件
- `data/03_societal_layer/`：社会层数据
- `output/01_midterm/`：中期阶段输出（LR/RF/GBM/LSTM 对比结果与图表）
- `output/02_impact_chain/`：影响链主输出图表与报告
- `output/03_societal_layer/`：社会层输出图表与情景子表

## 配置文件化参数

配置文件：`data/02_impact_chain/impact_chain_config.json`

- `severity_weights`：Severity 指标各组成项权重
  - `CO2`, `Temp`, `GlacierLoss`, `SeaLevel`, `Exposure`, `Damage`
- `scenario_growth_ppm_per_year`：情景下每年 CO2 增长量（ppm/year）
  - `Low emission`, `Medium emission`, `High emission`

只需修改该 JSON，即可同步影响：
- `build_impact_chain_dataset.py`（历史期 Severity）
- `impact_chain_analysis.py`（情景模拟与 Severity 曲线）

## 推荐运行顺序

在 PowerShell 中执行：

```powershell
python "e:\毕设\03_societal_layer\download_societal_indicators.py"
python "e:\毕设\02_impact_chain\download_glacier_data.py"
python "e:\毕设\02_impact_chain\download_sea_level_data.py"
python "e:\毕设\02_impact_chain\build_impact_chain_dataset.py"
python "e:\毕设\02_impact_chain\impact_chain_analysis.py"
```

## 关键输出

- 中期结果：`output/01_midterm/`（`baseline_results.txt`、`model_comparison_results.txt`、`lstm_results.txt` 及对应图）
- 主报告：`output/02_impact_chain/impact_chain_results.txt`
- 主情景：`output/02_impact_chain/impact_chain_scenarios_2021_2050.csv`
- 社会层图：`output/03_societal_layer/fig_flood_population_exposure.svg`
- 社会层情景子表：`output/03_societal_layer/scenarios_societal_columns_2021_2050.csv`

## 说明

社会层中的洪涝压力、暴露、损失为 **proxy 指标**（示意性），用于构建“可解释且可复现”的影响链，不等同于高分辨率淹没制图结果。
