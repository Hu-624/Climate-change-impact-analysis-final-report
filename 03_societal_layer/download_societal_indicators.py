# -*- coding: utf-8 -*-
"""
下载全球年度人口与 GDP（世界银行口径，datasets 仓库镜像），用于 impact chain 末端：
海平面相对上升 → 洪涝压力 proxy → 人口暴露 / 经济损失 proxy。

输出目录：e:\\毕设\\data\\03_societal_layer\\（与社会层数据单独存放）

数据来源（需在论文中引用）：
- https://github.com/datasets/population
- https://github.com/datasets/gdp
"""
import pandas as pd
from pathlib import Path


DATA_ROOT = Path(r"e:\毕设\data\03_societal_layer")
DATA_ROOT.mkdir(parents=True, exist_ok=True)

OUT_PATH = DATA_ROOT / "world_socio_indicators.csv"

POP_URL = "https://raw.githubusercontent.com/datasets/population/master/data/population.csv"
GDP_URL = "https://raw.githubusercontent.com/datasets/gdp/master/data/gdp.csv"


def main() -> None:
    pop = pd.read_csv(POP_URL)
    gdp = pd.read_csv(GDP_URL)

    world_pop = pop[
        (pop["Country Name"] == "World") | (pop["Country Code"] == "WLD")
    ][["Year", "Value"]].rename(columns={"Value": "Population"})
    world_pop = world_pop.drop_duplicates(subset=["Year"], keep="first")

    world_gdp = gdp[
        (gdp["Country Name"] == "World") | (gdp["Country Code"] == "WLD")
    ][["Year", "Value"]].rename(columns={"Value": "GDP_usd"})
    world_gdp = world_gdp.drop_duplicates(subset=["Year"], keep="first")

    merged = world_pop.merge(world_gdp, on="Year", how="outer").sort_values("Year")
    merged["Year"] = pd.to_numeric(merged["Year"], errors="coerce")
    merged = merged.dropna(subset=["Year"])
    merged["Year"] = merged["Year"].astype(int)
    merged = merged.sort_values("Year").reset_index(drop=True)
    merged["Population"] = merged["Population"].ffill()
    merged["GDP_usd"] = merged["GDP_usd"].ffill()

    merged.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print(f"Saved: {OUT_PATH}")
    print(f"Rows: {len(merged)} | Year: {merged['Year'].min()}-{merged['Year'].max()}")


if __name__ == "__main__":
    main()
