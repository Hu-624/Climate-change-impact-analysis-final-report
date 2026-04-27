# -*- coding: utf-8 -*-
"""
从 GPCC Full Data Monthly NetCDF 计算全球年均降水，输出 precip_annual.csv
使用前请安装: pip install netCDF4  （或 pip install xarray）
"""
from pathlib import Path
import re
import os
import shutil
import tempfile
import numpy as np
import pandas as pd

# 以项目根目录为基准，统一写入 data/01_midterm
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "01_midterm"
GPCC_DIR = DATA_DIR / "gpcc"
OUT_CSV = DATA_DIR / "precip_annual.csv"

try:
    import netCDF4 as nc
    HAS_NC = True
except ImportError:
    HAS_NC = False
try:
    import xarray as xr
    HAS_XR = True
except ImportError:
    HAS_XR = False

if not HAS_NC and not HAS_XR:
    print("请先安装其一: pip install netCDF4  或  pip install xarray")
    exit(1)


def area_weighted_mean_2d(precip_2d, lat_1d):
    """单月全球面积加权平均。precip_2d: (lat, lon), lat_1d: 纬度数组"""
    lat_rad = np.deg2rad(np.asarray(lat_1d, dtype=float))
    w = np.cos(lat_rad)
    w = np.broadcast_to(w[:, np.newaxis], precip_2d.shape)
    valid = ~np.isnan(precip_2d)
    if not np.any(valid):
        return np.nan
    return np.nansum(precip_2d * w) / np.nansum(np.where(valid, w, np.nan))


def process_file_netcdf4(path):
    """用 netCDF4 读一个 nc，返回 [(year, annual_mm), ...]"""
    if not path.exists():
        print("  文件不存在:", path)
        return []
    path_str = os.fspath(path.resolve())
    tmp = None
    try:
        ds = nc.Dataset(path_str, "r")
    except FileNotFoundError:
        # Windows 下 netCDF4 可能无法处理中文路径，复制到临时目录再读
        tmp = Path(tempfile.gettempdir()) / path.name
        shutil.copy2(path_str, tmp)
        ds = nc.Dataset(os.fspath(tmp), "r")

    vars_list = list(ds.variables.keys())
    pvar = None
    for name in ["precip", "p"]:
        if name in vars_list:
            pvar = ds.variables[name]
            break
    if pvar is None:
        ds.close()
        if tmp and tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass
        print("  未找到 precip/p 变量，当前变量:", vars_list)
        return []

    precip = pvar[:]
    lat = np.asarray(ds.variables["lat"][:] if "lat" in vars_list else ds.variables["latitude"][:])
    # 文件名如 full_data_monthly_v2022_1961_1970_10.nc → 取第2、3个四位数 1961,1970（第1个是版本年）
    stem = path.stem
    nums = re.findall(r"\d{4}", stem)
    if len(nums) >= 3:
        start_y, end_y = int(nums[1]), int(nums[2])
    elif len(nums) >= 2:
        start_y, end_y = int(nums[0]), int(nums[1])
    else:
        ds.close()
        if tmp and tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass
        return []

    ds.close()
    if tmp and tmp.exists():
        try:
            tmp.unlink()
        except Exception:
            pass

    if precip.ndim == 2:
        precip = precip[np.newaxis, :, :]
    ntime = precip.shape[0]
    monthly_means = []
    for t in range(ntime):
        monthly_means.append(area_weighted_mean_2d(precip[t], lat))
    monthly_means = np.array(monthly_means)

    n_years = end_y - start_y + 1
    expected_months = n_years * 12
    if ntime < expected_months:
        expected_months = ntime
        n_years = ntime // 12

    result = []
    for i in range(n_years):
        y = start_y + i
        idx = i * 12
        if idx + 12 <= len(monthly_means):
            annual_mm = float(np.nansum(monthly_means[idx : idx + 12]))
            result.append((y, annual_mm))
    return result


def process_file_xarray(path):
    """用 xarray 读一个 nc，返回 [(year, annual_mm), ...]"""
    ds = xr.open_dataset(path)
    pvar = None
    for name in ["precip", "p"]:
        if name in ds:
            pvar = ds[name]
            break
    if pvar is None:
        ds.close()
        return []

    stem = path.stem
    nums = re.findall(r"\d{4}", stem)
    if len(nums) >= 3:
        start_y, end_y = int(nums[1]), int(nums[2])
    elif len(nums) >= 2:
        start_y, end_y = int(nums[0]), int(nums[1])
    else:
        ds.close()
        return []

    lat = ds["lat"].values if "lat" in ds.coords else ds["latitude"].values
    precip = pvar.values
    ds.close()

    if precip.ndim == 2:
        precip = precip[np.newaxis, :, :]
    ntime = precip.shape[0]
    monthly_means = []
    for t in range(ntime):
        monthly_means.append(area_weighted_mean_2d(precip[t], lat))
    monthly_means = np.array(monthly_means)

    n_years = end_y - start_y + 1
    expected_months = n_years * 12
    if ntime < expected_months:
        n_years = ntime // 12

    result = []
    for i in range(n_years):
        y = start_y + i
        idx = i * 12
        if idx + 12 <= len(monthly_means):
            annual_mm = float(np.nansum(monthly_means[idx : idx + 12]))
            result.append((y, annual_mm))
    return result


def main():
    print("GPCC 目录:", GPCC_DIR.resolve())
    print("存在:", GPCC_DIR.exists())
    nc_files = sorted(GPCC_DIR.glob("*.nc"))
    if not nc_files:
        print("未找到 .nc 文件，请确认路径:", GPCC_DIR)
        return
    first = nc_files[0]
    print("第一个文件:", first.resolve(), "存在:", first.exists())

    all_rows = []
    process_fn = process_file_netcdf4 if HAS_NC else process_file_xarray
    for f in nc_files:
        print("处理:", f.name)
        rows = process_fn(f)
        all_rows.extend(rows)

    if not all_rows:
        print("未能解析出任何年份，请检查 NetCDF 中是否有 precip 或 p 变量。")
        return

    df = pd.DataFrame(all_rows, columns=["Year", "Precip_mm"])
    df = df.sort_values("Year").drop_duplicates(subset=["Year"])
    df.to_csv(OUT_CSV, index=False)
    print("\n已保存:", OUT_CSV)
    print(df.to_string(index=False))
    print("共 {} 年, 范围 {}–{}".format(len(df), df.Year.min(), df.Year.max()))


if __name__ == "__main__":
    main()
