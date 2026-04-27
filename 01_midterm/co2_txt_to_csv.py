import pandas as pd
from pathlib import Path

txt_path = Path(r"e:\毕设\data\01_midterm\co2_annmean_mlo.txt")
csv_path = Path(r"e:\毕设\data\01_midterm\co2_annmean_mlo.csv")

print("TXT path exists:", txt_path.exists())
print("TXT path:", txt_path)

# 1. 读原始 txt（跳过以 # 开头的注释行）
df = pd.read_csv(
    txt_path,
    comment="#",             # 跳过注释
    delim_whitespace=True,   # 用任意空白分隔
    header=None,
    names=["year", "mean", "uncertainty"]
)

print("DataFrame shape:", df.shape)
print(df.head())

# 2. 去掉缺失或无效行
df = df[df["mean"] > 0]

# 3. 保存为 CSV
df.to_csv(csv_path, index=False)

print("Saved to:", csv_path)