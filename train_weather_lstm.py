# -*- coding: utf-8 -*-
# 使用的深度学习框架：PyTorch
"""
课程大作业：基于深度学习的气象时间序列预测
深度学习框架：PyTorch
任务：
    使用过去若干个 10 分钟气象观测窗口，预测下一时刻气温 T (degC)。
运行方式：
    python train_weather_lstm.py
快速测试：
    python train_weather_lstm.py --quick
如果本文件与 weather.csv 放在同一目录，默认会自动读取同目录下的 weather.csv。
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# 数据集中固定使用的时间列和预测目标列。
DATE_COL = "date"
TARGET_COL = "T (degC)"

# 默认假设 weather.csv 与本脚本位于同一目录；所有训练结果也保存到同级输出目录。
DEFAULT_DATA_PATH = Path(__file__).resolve().with_name("weather.csv")
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().with_name("weather_full_score_results")


@dataclass
class DataConfig:
    """数据处理相关配置，集中管理划分比例、特征数量和可选工程特征开关。"""

    # 参与建模的相关性最高特征数量；设为 <=0 时表示不限制特征数。
    top_features: int = 12

    # 按时间顺序取前 70% 作为训练集，模型只在这部分数据上学习参数。
    train_ratio: float = 0.70

    # 训练集之后的 15% 作为验证集，用于调参和早停，不参与最终测试指标。
    val_ratio: float = 0.15

    # 是否把 OT 这一列纳入候选输入特征；默认不包含，避免不明确列含义带来的风险。
    include_ot: bool = False

    # 是否从 date 列提取小时和年内日期的周期特征。
    add_time_features: bool = False

    # 是否把风向角度转换成 sin/cos 两个周期特征。
    add_wind_direction_features: bool = False


@dataclass
class TrainConfig:
    """训练相关配置，包含批大小、训练轮数、学习率、早停等超参数。"""

    # 每次参数更新使用的样本数；较大 batch 更稳定，但会占用更多显存。
    batch_size: int = 256

    # 最终模型训练轮数上限；实际训练可能因为 early stopping 提前结束。
    final_epochs: int = 30

    # 调参阶段每组超参数训练的轮数上限，通常小于最终训练轮数以节省时间。
    tune_epochs: int = 8

    # 最终训练早停耐心值：验证集连续多少轮无提升后停止训练。
    patience: int = 6

    # 调参阶段的早停耐心值，设置更小以加快超参数筛选。
    tune_patience: int = 3

    # Adam 优化器学习率，控制每次参数更新的步长。
    learning_rate: float = 1e-3

    # 权重衰减系数，用于轻微 L2 正则化，降低过拟合风险。
    weight_decay: float = 1e-5

    # Dropout 比例，用于随机丢弃部分神经元输出，增强泛化能力。
    dropout: float = 0.20

    # 随机种子，用于控制 numpy、random 和 PyTorch 的随机过程。
    seed: int = 42

    # 预测对比图中展示的连续测试点数量，避免整条曲线过密。
    prediction_plot_points: int = 200

    # 注意力热力图展示的测试样本数量，过多会导致图片难以阅读。
    attention_plot_samples: int = 64


@dataclass(frozen=True)
class ModelConfig:
    """单组 LSTM 结构超参数；frozen=True 保证调参记录不会被意外修改。"""

    # 输入窗口长度，即使用过去多少个时间步预测下一时刻。
    window_size: int

    # LSTM 隐藏状态维度，数值越大模型容量越强但训练成本越高。
    hidden_size: int

    # LSTM 堆叠层数，层数大于 1 时层间 dropout 才会生效。
    num_layers: int

    def label(self) -> str:
        """生成可读的配置名称，用于日志、图表和调参结果文件。"""

        return f"win{self.window_size}_hid{self.hidden_size}_layers{self.num_layers}"


def set_seed(seed: int) -> None:
    """固定随机种子，减少多次运行之间的数据打乱和参数初始化差异。"""

    # 固定 Python 标准库 random 的随机性，例如未来若加入随机采样会受此控制。
    random.seed(seed)

    # 固定 numpy 的随机性，例如绘图区间随机选择使用 numpy 随机数。
    np.random.seed(seed)

    # 固定 PyTorch CPU 上的随机性，例如模型参数初始化。
    torch.manual_seed(seed)

    # 固定 PyTorch CUDA 上的随机性；即使当前机器无 GPU，调用也不会影响运行。
    torch.cuda.manual_seed_all(seed)

    # 保持 cuDNN benchmark 可让 GPU 自动选择更快算法；本任务更重视训练速度。
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def parse_int_list(value: str) -> list[int]:
    """把命令行里的逗号分隔整数转换成列表，例如 '24,36,48' -> [24, 36, 48]。"""

    return [int(item.strip()) for item in value.split(",") if item.strip()]


def load_weather_csv(path: Path) -> tuple[pd.DataFrame, list[str], dict[str, object]]:
    """读取气象 CSV，校验必要列，并把非数值内容统一转成缺失值以便后续清洗。"""

    # 先检查文件是否存在，避免 pandas 报出更难定位的底层文件错误。
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件：{path}")

    # 读取 CSV 为 DataFrame；后续所有清洗、划分和特征选择都基于这个表格对象。
    df = pd.read_csv(path)

    # date 列是时间排序和绘图横轴的基础，缺失时无法建立时间序列样本。
    if DATE_COL not in df.columns:
        raise ValueError(f"CSV 中缺少 {DATE_COL!r} 列。实际列名：{list(df.columns)}")

    # T (degC) 是监督学习标签，缺失时无法计算训练损失。
    if TARGET_COL not in df.columns:
        raise ValueError(f"CSV 中缺少目标列 {TARGET_COL!r}。实际列名：{list(df.columns)}")

    # 时间序列必须按时间顺序建模，因此先解析日期，再删除无效时间并排序。
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

    # 删除日期解析失败的行，否则这些行无法确定先后顺序。
    df = df.dropna(subset=[DATE_COL]).sort_values(DATE_COL).reset_index(drop=True)

    # 除 date 外的列都视为候选数值特征；无法转换的内容会变成 NaN。
    numeric_cols: list[str] = []
    for col in df.columns:
        # date 是时间索引，不作为普通数值特征参与相关性筛选。
        if col == DATE_COL:
            continue

        # errors="coerce" 会把非法字符串变成 NaN，后续统一插值/填补。
        df[col] = pd.to_numeric(df[col], errors="coerce")

        # 记录成功尝试转数值的列，后面缺失值处理只操作这些列。
        numeric_cols.append(col)

    # 记录加载阶段的基础统计信息，最后写入 summary，方便报告中说明数据规模和缺失情况。
    report = {
        # 原始有效时间行数。
        "rows": int(len(df)),
        # 数据列总数，包含 date 列。
        "columns": int(len(df.columns)),
        # 数据时间范围起点。
        "date_start": str(df[DATE_COL].min()),
        # 数据时间范围终点。
        "date_end": str(df[DATE_COL].max()),
        # 气象数据里常见的 -9999 哨兵值数量。
        "minus_9999_cells": int((df[numeric_cols] == -9999.0).sum().sum()),
        # 转换为数值后已经存在的 NaN 数量。
        "initial_nan_cells": int(df[numeric_cols].isna().sum().sum()),
    }
    # 常见气象数据会用 -9999 表示无效观测，这里先替换成 NaN 统一处理。
    df[numeric_cols] = df[numeric_cols].replace(-9999.0, np.nan)
    return df, numeric_cols, report


def add_optional_features(
    df: pd.DataFrame,
    numeric_cols: list[str],
    add_time_features: bool,
    add_wind_direction_features: bool,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """根据命令行开关添加时间周期特征和风向周期特征。"""

    df = df.copy()

    # 复制数值列列表，避免在函数内部修改外部传入的原列表。
    numeric_cols = list(numeric_cols)

    # 记录本函数实际新增的列名，后续特征选择时会强制保留这些工程特征。
    added_cols: list[str] = []

    def add_numeric_col(name: str, values: np.ndarray) -> None:
        """把新生成的特征同时登记到 DataFrame、数值列列表和新增列列表中。"""

        # 将新特征写入 DataFrame，列名由调用处指定。
        df[name] = values

        # 新特征也要加入 numeric_cols，否则后续缺失值清洗和相关性计算看不到它。
        if name not in numeric_cols:
            numeric_cols.append(name)

        # added_cols 只记录本次新增的工程特征，用于后续 always_include。
        if name not in added_cols:
            added_cols.append(name)

    if add_time_features:
        # 取出日期列，便于使用 pandas 的 dt 访问小时、分钟、秒、年内天数等属性。
        date_series = df[DATE_COL]

        # 小时和一年中的日期都是周期变量，直接用数值会让 23:59 与 00:00 看起来相距很远。
        # sin/cos 编码可以保留这种循环关系，适合神经网络学习日周期和年周期。
        # 将一天内的时刻换算成秒数，例如 01:30:00 -> 5400 秒。
        seconds_in_day = (
            date_series.dt.hour.to_numpy(dtype=np.float64) * 3600.0
            + date_series.dt.minute.to_numpy(dtype=np.float64) * 60.0
            + date_series.dt.second.to_numpy(dtype=np.float64)
        )

        # day_phase 落在 [0, 1) 附近，表示一天内的相对位置。
        day_phase = seconds_in_day / 86400.0

        # day_of_year 把年内第几天和一天内的小数部分合并，形成连续年周期位置。
        day_of_year = date_series.dt.dayofyear.to_numpy(dtype=np.float64) - 1.0 + day_phase

        # 闰年一年 366 天，平年一年 365 天，避免年周期相位计算偏移。
        year_length = np.where(date_series.dt.is_leap_year.to_numpy(), 366.0, 365.0)

        # year_phase 表示一年内的相对位置，范围大致为 [0, 1)。
        year_phase = day_of_year / year_length

        # sin/cos 成对出现，模型才能区分周期变量的完整相位。
        add_numeric_col("hour_sin", np.sin(2.0 * np.pi * day_phase))
        add_numeric_col("hour_cos", np.cos(2.0 * np.pi * day_phase))
        add_numeric_col("dayofyear_sin", np.sin(2.0 * np.pi * year_phase))
        add_numeric_col("dayofyear_cos", np.cos(2.0 * np.pi * year_phase))

    if add_wind_direction_features and "wd (deg)" in df.columns:
        # 风向 0 度和 360 度实际接近，也用 sin/cos 表达环形角度。
        # 先把角度转为弧度，因为 numpy 的三角函数输入单位是弧度。
        wd_radians = np.deg2rad(pd.to_numeric(df["wd (deg)"], errors="coerce").to_numpy(dtype=np.float64))

        # wd_sin 和 wd_cos 共同表达风向，避免角度边界处的不连续问题。
        add_numeric_col("wd_sin", np.sin(wd_radians))
        add_numeric_col("wd_cos", np.cos(wd_radians))

    return df, numeric_cols, added_cols


def split_by_time_order(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按时间顺序划分训练集、验证集、测试集，避免未来数据泄漏到过去。"""

    # n_rows 是完整时间序列的行数，用于计算切分边界。
    n_rows = len(df)

    # 训练集结束位置，例如 70% 数据作为训练集。
    train_end = int(n_rows * train_ratio)

    # 验证集结束位置，剩余部分自然成为测试集。
    val_end = int(n_rows * (train_ratio + val_ratio))

    # 使用 iloc 按位置切分，并 copy 避免后续修改时触发 pandas 视图警告。
    return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()


def clean_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    numeric_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float], dict[str, int]]:
    """分别清洗三份数据，并只使用训练集统计量填补剩余缺失值。"""

    def interpolate(frame: pd.DataFrame) -> pd.DataFrame:
        """在线性插值的基础上向两端补齐，适合连续时间序列中的少量缺失点。"""

        # copy 后再写入，保证不会意外修改外部 DataFrame。
        frame = frame.copy()

        # method="linear" 根据前后观测值线性补齐中间缺失点。
        frame[numeric_cols] = frame[numeric_cols].interpolate(
            method="linear",
            # limit_direction="both" 允许向前和向后补，处理序列开头/结尾的缺失。
            limit_direction="both",
        )
        return frame

    # 记录清洗前各数据集缺失值数量，用于最后 summary 展示数据清洗效果。
    missing = {
        "train_nan_before": int(train_df[numeric_cols].isna().sum().sum()),
        "val_nan_before": int(val_df[numeric_cols].isna().sum().sum()),
        "test_nan_before": int(test_df[numeric_cols].isna().sum().sum()),
    }

    # 训练集先插值，再计算训练集各列中位数；验证集和测试集只能使用训练集统计量补缺。
    train_df = interpolate(train_df)

    # 中位数比均值更不容易受极端异常值影响，适合作为兜底填充值。
    train_medians = train_df[numeric_cols].median(numeric_only=True)

    # 训练集插值后仍可能有整列缺失等情况，此时用训练集中位数补齐。
    train_df[numeric_cols] = train_df[numeric_cols].fillna(train_medians)

    # 验证集同样先按自身时间顺序插值，保持序列局部连续性。
    val_df = interpolate(val_df)

    # 验证集剩余 NaN 用训练集中位数填补，防止验证集统计量泄漏进训练流程。
    val_df[numeric_cols] = val_df[numeric_cols].fillna(train_medians)

    # 测试集也只允许使用训练集统计量兜底填补，模拟真实未来数据预测场景。
    test_df = interpolate(test_df)
    test_df[numeric_cols] = test_df[numeric_cols].fillna(train_medians)

    # 记录清洗后缺失值数量，正常情况下三者都应为 0。
    missing.update(
        {
            "train_nan_after": int(train_df[numeric_cols].isna().sum().sum()),
            "val_nan_after": int(val_df[numeric_cols].isna().sum().sum()),
            "test_nan_after": int(test_df[numeric_cols].isna().sum().sum()),
        }
    )
    if missing["train_nan_after"] or missing["val_nan_after"] or missing["test_nan_after"]:
        # 若仍有 NaN，说明某些列无法被插值或中位数填补，继续训练会让损失变成 NaN。
        raise ValueError(f"缺失值处理后仍存在 NaN：{missing}")

    return train_df, val_df, test_df, train_medians.to_dict(), missing


def select_features(
    train_df: pd.DataFrame,
    numeric_cols: list[str],
    top_features: int,
    include_ot: bool,
    always_include: list[str] | None = None,
) -> tuple[list[str], pd.Series]:
    """按训练集内与目标温度的相关性选择输入特征，避免用验证/测试信息做特征筛选。"""

    candidate_cols = list(numeric_cols)

    # OT 列默认排除；只有用户明确传入 --include-ot 时才作为候选特征。
    if not include_ot and "OT" in candidate_cols:
        candidate_cols.remove("OT")

    # always_include 中不存在于候选列的名称会被忽略，避免后续索引错误。
    always_include = [col for col in (always_include or []) if col in candidate_cols]

    # 只在训练集上计算皮尔逊相关系数，按绝对值排序选取最相关的若干列。
    corr = train_df[candidate_cols].corr(numeric_only=True)[TARGET_COL]

    # dropna 去掉无法计算相关性的列；按绝对相关性从强到弱排列。
    corr = corr.dropna().sort_values(key=lambda s: s.abs(), ascending=False)

    # top_features <= 0 表示使用所有有效候选特征。
    if top_features <= 0 or top_features >= len(corr):
        feature_cols = list(corr.index)
    else:
        # 取相关性排名前 top_features 的列作为模型输入。
        feature_cols = list(corr.head(top_features).index)
        if TARGET_COL not in feature_cols:
            # 目标列本身的历史值通常是最强基线特征，确保被包含在输入窗口里。
            feature_cols = [TARGET_COL] + feature_cols[: max(top_features - 1, 0)]

    for col in always_include:
        # 工程特征由用户显式开启，即使相关性不在 top_features 内也保留。
        if col not in feature_cols:
            feature_cols.append(col)

    if len(feature_cols) < 5:
        # 特征过少会让模型输入信息不足，也可能说明数据列读取或筛选出了问题。
        raise ValueError(f"至少需要 5 个输入特征，当前只有 {len(feature_cols)} 个。")
    return feature_cols, corr


def fit_scaler(train_df: pd.DataFrame, feature_cols: list[str]) -> dict[str, object]:
    """只基于训练集拟合标准化参数，避免验证集和测试集信息泄漏。"""

    # 每个输入特征单独计算均值，用于 z-score 标准化。
    feature_mean = train_df[feature_cols].mean()

    # ddof=0 使用总体标准差；replace 防止常数列标准差为 0 导致除零。
    feature_std = train_df[feature_cols].std(ddof=0).replace(0.0, 1.0)

    # 目标列的均值单独保存，用于标签标准化和预测结果反标准化。
    target_mean = float(train_df[TARGET_COL].mean())

    # 目标列标准差单独保存；训练损失在标准化尺度上计算更稳定。
    target_std = float(train_df[TARGET_COL].std(ddof=0))
    if target_std == 0:
        # 防止目标值方差为 0 时标准化出现除零错误。
        target_std = 1.0
    return {
        # 字典形式便于写入 json 或跟模型权重一起保存。
        "feature_mean": feature_mean.to_dict(),
        "feature_std": feature_std.to_dict(),
        "target_mean": target_mean,
        "target_std": target_std,
    }


def make_windows(
    frame: pd.DataFrame,
    feature_cols: list[str],
    scaler: dict[str, object],
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把连续时间序列切成监督学习样本：过去 window_size 步预测下一步温度。"""

    # 从 scaler 中恢复训练集拟合出的特征均值。
    feature_mean = pd.Series(scaler["feature_mean"])

    # 从 scaler 中恢复训练集拟合出的特征标准差。
    feature_std = pd.Series(scaler["feature_std"])

    # 目标均值用于把标签转成标准化尺度。
    target_mean = float(scaler["target_mean"])

    # 目标标准差用于把标签转成标准化尺度。
    target_std = float(scaler["target_std"])

    # 输入特征和预测目标都转成 float32，便于直接喂给 PyTorch。
    x_values = ((frame[feature_cols] - feature_mean) / feature_std).to_numpy(dtype=np.float32)

    # y_values 是每个时间点的标准化温度标签，后面会错位一格作为下一步目标。
    y_values = ((frame[TARGET_COL] - target_mean) / target_std).to_numpy(dtype=np.float32)

    # 样本数等于总行数减去窗口长度，因为每个样本还需要窗口后的下一步标签。
    sample_count = len(frame) - window_size
    if sample_count <= 0:
        raise ValueError(f"数据量不足，无法构造 window_size={window_size} 的样本。")

    # x 的形状为 [样本数, 窗口长度, 特征数]，符合 batch_first=True 的 LSTM 输入格式。
    x = np.empty((sample_count, window_size, len(feature_cols)), dtype=np.float32)

    # y 的形状为 [样本数]，每个元素对应一个下一时刻温度标签。
    y = np.empty(sample_count, dtype=np.float32)
    for i in range(sample_count):
        # 第 i 个样本使用 [i, i + window_size) 的历史窗口，
        # 标签是窗口之后的第一个目标值，即 i + window_size。
        x[i] = x_values[i : i + window_size]
        y[i] = y_values[i + window_size]

    # times 与 y 一一对应，用于测试集预测结果绘图和导出 CSV。
    times = frame[DATE_COL].iloc[window_size:].to_numpy()
    return x, y, times


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    """把 numpy 数组包装成 PyTorch DataLoader，统一供训练、验证和测试使用。"""

    # TensorDataset 会按相同下标同时返回输入窗口 xb 和标签 yb。
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))

    # 训练集 shuffle=True，验证/测试集 shuffle=False 以保持输出顺序可追踪。
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


class AttentionLSTMRegressor(nn.Module):
    """LSTM + 注意力机制的点预测模型，输出下一时刻标准化温度。"""

    def __init__(self, input_dim: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()

        # PyTorch 的 LSTM dropout 只在层数大于 1 时生效，单层时显式设为 0。
        lstm_dropout = dropout if num_layers > 1 else 0.0

        # LSTM 负责从多变量历史窗口中提取时间依赖表示。
        self.lstm = nn.LSTM(
            # input_size 等于每个时间步的特征数量。
            input_size=input_dim,
            # hidden_size 是每个时间步输出隐藏状态的维度。
            hidden_size=hidden_size,
            # num_layers 控制 LSTM 堆叠深度。
            num_layers=num_layers,
            # batch_first=True 表示输入张量形状为 [batch, seq_len, feature]。
            batch_first=True,
            # 多层 LSTM 的层间 dropout，单层时已经设为 0。
            dropout=lstm_dropout,
        )

        # 注意力层为窗口内每个时间步打分，后续通过 softmax 得到权重。
        self.attention = nn.Sequential(
            # 先把每个时间步 hidden_size 维隐藏状态映射到同维度空间。
            nn.Linear(hidden_size, hidden_size),
            # Tanh 提供非线性，使注意力打分不只是线性变换。
            nn.Tanh(),
            # 输出 1 个标量分数，表示该时间步的重要性。
            nn.Linear(hidden_size, 1),
        )
        head_hidden = max(8, hidden_size // 2)

        # 回归头把加权后的上下文向量映射成一个温度预测值。
        self.head = nn.Sequential(
            # LayerNorm 稳定上下文向量尺度，有助于后续全连接层训练。
            nn.LayerNorm(hidden_size),
            # 第一层全连接将 hidden_size 压缩到较小隐藏层。
            nn.Linear(hidden_size, head_hidden),
            # ReLU 增加非线性表达能力。
            nn.ReLU(),
            # Dropout 降低回归头过拟合风险。
            nn.Dropout(dropout),
            # 最终输出 1 个值，即标准化后的下一时刻温度。
            nn.Linear(head_hidden, 1),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """前向传播；return_attention=True 时同时返回时间步注意力权重。"""

        # h 的形状为 [batch, window_size, hidden_size]，保留了每个时间步的隐藏状态。
        h, _ = self.lstm(x)

        # 对窗口内每个时间步计算注意力分数，再归一化成权重。
        score = self.attention(h).squeeze(-1)

        # softmax 沿时间维 dim=1 归一化，使每个样本的窗口权重和为 1。
        weight = torch.softmax(score, dim=1)

        # 加权求和得到整个历史窗口的上下文表示。
        context = torch.sum(h * weight.unsqueeze(-1), dim=1)

        # 回归头输出形状为 [batch, 1]，squeeze 后变成 [batch] 以匹配标签形状。
        pred = self.head(context).squeeze(-1)

        # 绘制注意力热力图时需要返回 weight；普通训练/预测只返回 pred。
        if return_attention:
            return pred, weight
        return pred


class ResidualAttentionLSTM(AttentionLSTMRegressor):
    """残差版 Attention LSTM：结构相同，但训练目标是标准化 delta_T 而不是绝对温度。"""


class MLPBaseline(nn.Module):
    """多层感知机基线模型：直接展平时间窗口，不显式建模时序递归关系。"""

    def __init__(self, input_dim: int, window_size: int, dropout: float) -> None:
        super().__init__()

        # 展平后维度 = 特征数 * 窗口长度。
        flat_dim = input_dim * window_size

        # MLP 不使用循环结构，直接把整个窗口展平成一个长向量做回归。
        self.net = nn.Sequential(
            # [batch, window_size, feature] -> [batch, window_size * feature]。
            nn.Flatten(),
            # 第一层全连接提取较宽的非线性组合特征。
            nn.Linear(flat_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            # 第二层继续压缩表示。
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            # 输出一个标准化温度预测值。
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输出标准化温度预测，形状为 [batch]。"""

        return self.net(x).squeeze(-1)


class ProbabilisticAttentionLSTM(nn.Module):
    """概率预测模型，输出均值和对数方差，用于构造不确定性区间。"""

    def __init__(self, input_dim: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()

        # 与普通 Attention LSTM 一样，单层 LSTM 不启用层间 dropout。
        lstm_dropout = dropout if num_layers > 1 else 0.0

        # 主干 LSTM 提取时间序列隐藏状态。
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )

        # 概率模型也使用同样的注意力机制聚合窗口内隐藏状态。
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        head_hidden = max(8, hidden_size // 2)

        # 最后一层输出 2 个值：预测均值 mean 和 log variance。
        self.head = nn.Sequential(
            # 先归一化上下文向量，减少尺度波动。
            nn.LayerNorm(hidden_size),
            # 降维到较小隐藏层。
            nn.Linear(hidden_size, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            # 输出 [mean, log_var] 两个分量。
            nn.Linear(head_hidden, 2),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """前向传播，返回标准化尺度上的均值和 log variance。"""

        # h 保存窗口内所有时间步的 LSTM 隐藏状态。
        h, _ = self.lstm(x)

        # 注意力分数和权重的计算与点预测模型一致。
        score = self.attention(h).squeeze(-1)
        weight = torch.softmax(score, dim=1)

        # 根据注意力权重聚合成一个样本级上下文向量。
        context = torch.sum(h * weight.unsqueeze(-1), dim=1)

        # head 输出二维张量：[batch, 2]。
        out = self.head(context)

        # 第 0 列作为预测均值。
        mean = out[:, 0]

        # 限制方差范围，避免训练早期数值爆炸或方差过小导致 NLL 不稳定。
        log_var = out[:, 1].clamp(min=-6.0, max=4.0)

        # 若需要分析注意力，则连同 weight 一起返回。
        if return_attention:
            return mean, log_var, weight
        return mean, log_var


class NaiveLastValueBaseline:
    """No-training baseline that repeats the last observed temperature in the input window."""

    def __init__(self, feature_cols: list[str], scaler: dict[str, object]) -> None:
        """记录目标列在输入特征中的位置，以及反标准化所需的均值和标准差。"""

        if TARGET_COL not in feature_cols:
            raise ValueError(f"{TARGET_COL!r} must be included in feature_cols for NaiveLastValueBaseline.")
        self.target_index = feature_cols.index(TARGET_COL)
        self.target_mean = float(scaler["feature_mean"][TARGET_COL])
        self.target_std = float(scaler["feature_std"][TARGET_COL])

    def predict_celsius(self, x: np.ndarray) -> np.ndarray:
        """直接取每个输入窗口最后一个观测温度作为下一步预测。"""

        return x[:, -1, self.target_index] * self.target_std + self.target_mean

    def __repr__(self) -> str:
        return (
            "NaiveLastValueBaseline("
            "prediction=last observed T (degC) in the input window, trainable_parameters=0)"
        )


def gaussian_nll(mean: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """高斯负对数似然损失，用均值和方差同时学习预测值与不确定性。"""

    # 对数方差形式比直接预测方差更稳定，也能保证 exp(log_var) 恒为正。
    return 0.5 * torch.mean(log_var + (target - mean) ** 2 / torch.exp(log_var))


def eval_point_mse(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """在验证集或测试集上计算点预测模型的平均 MSE。"""

    # eval() 会关闭 Dropout 等训练专用行为，保证评估结果稳定。
    model.eval()

    # loss_sum 累加所有样本的平方误差总和，最后再除以样本数。
    loss_sum = 0.0

    # count 记录参与评估的样本数量，避免最后一批大小不同造成均值错误。
    count = 0

    # reduction="sum" 让每个 batch 返回误差总和，方便跨 batch 精确加权平均。
    criterion = nn.MSELoss(reduction="sum")
    with torch.no_grad():
        for xb, yb in loader:
            # 评估阶段不需要反向传播，只累加总损失和样本数。
            xb = xb.to(device)
            yb = yb.to(device)

            # 前向得到标准化尺度上的预测值。
            pred = model(xb)

            # 当前 batch 的损失加入总损失。
            loss_sum += float(criterion(pred, yb).item())

            # 当前 batch 样本数加入总计数。
            count += int(yb.shape[0])

    # max(count, 1) 防止极端空 loader 时出现除零。
    return loss_sum / max(count, 1)


def eval_prob_nll(model: ProbabilisticAttentionLSTM, loader: DataLoader, device: torch.device) -> float:
    """在验证集或测试集上计算概率 LSTM 的平均高斯 NLL。"""

    model.eval()
    loss_sum = 0.0
    count = 0
    with torch.no_grad():
        for xb, yb in loader:
            # 概率模型返回均值和 log_var，损失函数会同时惩罚误差和不合理的不确定性。
            xb = xb.to(device)
            yb = yb.to(device)
            mean, log_var = model(xb)
            loss = gaussian_nll(mean, log_var, yb)

            # NLL 函数内部返回 batch 平均值，因此这里乘回 batch_size 方便全局平均。
            batch_size = int(yb.shape[0])
            loss_sum += float(loss.item()) * batch_size
            count += batch_size
    return loss_sum / max(count, 1)


def train_point_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
    name: str,
    max_epochs: int,
    patience: int,
) -> tuple[nn.Module, list[dict[str, float]], float]:
    """训练输出单一预测值的模型，并用验证集早停保存最佳参数。"""

    # 把模型参数移动到 CPU 或 CUDA 设备。
    model = model.to(device)

    # Adam 同时使用一阶和二阶矩估计，适合神经网络回归任务。
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    # 当验证损失不再下降时，调度器会把学习率乘以 factor。
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(1, patience // 2),
    )

    # 点预测任务使用均方误差作为训练目标。
    criterion = nn.MSELoss()

    # best_state 保存验证损失最低时的参数，训练结束后会恢复到该状态。
    best_state = copy.deepcopy(model.state_dict())

    # best_val 初始化为无穷大，保证第一轮验证结果一定会成为当前最佳。
    best_val = float("inf")

    # bad_epochs 统计连续没有改进的 epoch 数，用于 early stopping。
    bad_epochs = 0

    # history 保存每轮训练/验证损失和学习率，最后写入 CSV 并绘制损失曲线。
    history: list[dict[str, float]] = []

    # epoch 从 1 开始便于打印日志和实验报告阅读。
    for epoch in range(1, max_epochs + 1):
        # train() 开启 Dropout 等训练行为。
        model.train()

        # 当前 epoch 的训练损失累加器。
        loss_sum = 0.0

        # 当前 epoch 已处理样本数量。
        count = 0
        for xb, yb in train_loader:
            # 输入窗口移动到目标设备。
            xb = xb.to(device)

            # 标签移动到目标设备。
            yb = yb.to(device)

            # 标准 PyTorch 训练步骤：清梯度 -> 前向 -> 计算损失 -> 反传 -> 更新参数。
            optimizer.zero_grad(set_to_none=True)

            # 前向传播得到模型预测。
            pred = model(xb)

            # 比较预测值和真实标签，得到当前 batch 的 MSE。
            loss = criterion(pred, yb)

            # 根据损失反向传播，计算每个可训练参数的梯度。
            loss.backward()

            # 梯度裁剪可以降低 LSTM 训练中梯度爆炸的风险。
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # 根据梯度更新模型参数。
            optimizer.step()

            # 当前 batch 的样本数。
            batch_size = int(yb.shape[0])

            # criterion 默认返回 batch 平均损失，这里乘样本数转成总损失。
            loss_sum += float(loss.item()) * batch_size

            # 累加样本数，用于计算整个 epoch 的平均训练损失。
            count += batch_size

        # 当前 epoch 的平均训练 MSE。
        train_loss = loss_sum / max(count, 1)

        # 用验证集评估泛化表现，不参与梯度更新。
        val_loss = eval_point_mse(model, val_loader, device)

        # 验证集损失停滞时自动降低学习率。
        scheduler.step(val_loss)

        # 读取当前学习率，记录到训练历史。
        lr = float(optimizer.param_groups[0]["lr"])

        # 保存当前 epoch 的核心训练日志。
        history.append({"epoch": float(epoch), "train_loss": train_loss, "val_loss": val_loss, "lr": lr})

        # 控制台打印方便观察训练是否收敛。
        print(f"[{name}] epoch {epoch:03d} | train_mse={train_loss:.6f} | val_mse={val_loss:.6f} | lr={lr:.2e}")

        if val_loss < best_val - 1e-6:
            # 只有验证集有足够小的改进时才更新最佳模型，1e-6 用于过滤浮点噪声。
            best_val = val_loss

            # 深拷贝当前最佳参数，避免后续训练继续修改同一份 state_dict。
            best_state = copy.deepcopy(model.state_dict())

            # 有提升就重置早停计数器。
            bad_epochs = 0
        else:
            # 没有提升则累计一次坏轮数。
            bad_epochs += 1

        if bad_epochs >= patience:
            # 连续若干轮没有提升则提前停止，避免过拟合并节省时间。
            print(f"[{name}] Early stopping. best_val_mse={best_val:.6f}")
            break

    # 恢复到验证集表现最好的那一轮参数，而不是最后一轮参数。
    model.load_state_dict(best_state)

    # 返回训练好的模型、训练历史和最佳验证损失。
    return model, history, best_val


def train_prob_model(
    model: ProbabilisticAttentionLSTM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
    max_epochs: int,
    patience: int,
) -> tuple[ProbabilisticAttentionLSTM, list[dict[str, float]], float]:
    """训练概率 LSTM，优化目标为高斯负对数似然而不是普通 MSE。"""

    # 概率模型同样先移动到指定设备。
    model = model.to(device)

    # 优化器配置与点预测模型保持一致，便于公平比较。
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    # 概率模型根据验证 NLL 调整学习率。
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=max(1, patience // 2),
    )

    # 保存验证 NLL 最低时的模型参数。
    best_state = copy.deepcopy(model.state_dict())

    best_val = float("inf")
    bad_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        loss_sum = 0.0
        count = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            # 概率模型的前向结果包含均值和 log_var，两者共同参与 NLL 损失。
            optimizer.zero_grad(set_to_none=True)
            mean, log_var = model(xb)

            # 高斯 NLL 同时利用均值误差和预测方差。
            loss = gaussian_nll(mean, log_var, yb)

            loss.backward()

            # 概率模型也进行梯度裁剪，保持 LSTM 训练稳定。
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_size = int(yb.shape[0])
            loss_sum += float(loss.item()) * batch_size
            count += batch_size

        train_nll = loss_sum / max(count, 1)

        # 验证集 NLL 越低，说明均值预测和不确定性估计整体越好。
        val_nll = eval_prob_nll(model, val_loader, device)

        scheduler.step(val_nll)
        lr = float(optimizer.param_groups[0]["lr"])
        history.append({"epoch": float(epoch), "train_nll": train_nll, "val_nll": val_nll, "lr": lr})
        print(f"[ProbLSTM] epoch {epoch:03d} | train_nll={train_nll:.6f} | val_nll={val_nll:.6f} | lr={lr:.2e}")

        if val_nll < best_val - 1e-6:
            # 验证 NLL 有提升时更新最佳参数。
            best_val = val_nll
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            # 验证 NLL 没有提升时累计早停计数。
            bad_epochs += 1

        if bad_epochs >= patience:
            # 达到耐心值后停止训练，避免概率模型继续过拟合。
            print(f"[ProbLSTM] Early stopping. best_val_nll={best_val:.6f}")
            break

    # 训练结束后恢复验证 NLL 最低的模型参数。
    model.load_state_dict(best_state)
    return model, history, best_val


def predict_point(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """批量生成点预测结果，并返回预测值和真实标签，二者仍处于标准化尺度。"""

    model.eval()

    # preds 保存每个 batch 的预测值。
    preds: list[np.ndarray] = []

    # truth 保存每个 batch 的真实标签。
    truth: list[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            # 预测结果先搬回 CPU，再转成 numpy，方便后续反标准化和绘图。
            pred = model(xb.to(device)).detach().cpu().numpy()

            # append 后最后统一 concatenate，比循环中频繁拼接更高效。
            preds.append(pred)
            truth.append(yb.numpy())

    # 返回完整测试集/验证集的连续预测结果。
    return np.concatenate(preds), np.concatenate(truth)


def predict_prob(
    model: ProbabilisticAttentionLSTM,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """批量生成概率模型输出，返回标准化尺度上的 mean、log_var 和真实标签。"""

    model.eval()

    # means 保存各 batch 的均值预测。
    means: list[np.ndarray] = []

    # log_vars 保存各 batch 的对数方差预测。
    log_vars: list[np.ndarray] = []

    # truth 保存真实标准化标签。
    truth: list[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            # 概率模型一次前向返回 mean 和 log_var。
            mean, log_var = model(xb.to(device))
            means.append(mean.detach().cpu().numpy())
            log_vars.append(log_var.detach().cpu().numpy())
            truth.append(yb.numpy())
    return np.concatenate(means), np.concatenate(log_vars), np.concatenate(truth)


def inverse_target(values: np.ndarray, scaler: dict[str, object]) -> np.ndarray:
    """把标准化后的温度值还原到原始摄氏度尺度。"""

    # 标准化公式为 z=(x-mean)/std，所以反变换为 x=z*std+mean。
    return values * float(scaler["target_std"]) + float(scaler["target_mean"])


def inverse_std(values: np.ndarray, scaler: dict[str, object]) -> np.ndarray:
    """把标准化尺度上的标准差还原到摄氏度尺度；标准差不需要加均值。"""

    return values * float(scaler["target_std"])


def last_window_target_celsius(
    x: np.ndarray,
    feature_cols: list[str],
    scaler: dict[str, object],
) -> np.ndarray:
    """取每个输入窗口最后一个历史温度，并还原到摄氏度。"""

    # 残差基线必须知道温度列在输入特征中的位置。
    if TARGET_COL not in feature_cols:
        raise ValueError(f"{TARGET_COL!r} must be included in feature_cols.")

    # 找到 T (degC) 在特征维度中的下标。
    target_index = feature_cols.index(TARGET_COL)

    # 输入 x 使用 feature scaler 标准化，因此这里使用 feature_mean/feature_std 反变换。
    target_mean = float(scaler["feature_mean"][TARGET_COL])
    target_std = float(scaler["feature_std"][TARGET_COL])

    # x[:, -1, target_index] 表示每个样本窗口中最后一个时间步的温度特征。
    return x[:, -1, target_index] * target_std + target_mean


def compute_delta_celsius(
    x: np.ndarray,
    y_scaled: np.ndarray,
    feature_cols: list[str],
    scaler: dict[str, object],
) -> np.ndarray:
    """计算真实下一步温度相对窗口最后温度的变化量 delta_T。"""

    # delta_T = 下一时刻真实温度 - 输入窗口最后一个温度。
    # 残差模型学习的是变化量，而不是直接学习绝对温度。
    return inverse_target(y_scaled, scaler) - last_window_target_celsius(x, feature_cols, scaler)


def fit_delta_scaler(delta_values: np.ndarray) -> dict[str, float]:
    """拟合残差模型目标 delta_T 的均值和标准差。"""

    # delta_mean 用于把变化量居中，使模型更容易学习正负波动。
    delta_mean = float(np.mean(delta_values))

    # delta_std 用于把变化量缩放到稳定尺度。
    delta_std = float(np.std(delta_values))
    if delta_std == 0:
        # 极端情况下 delta 全相同，使用 1.0 避免除零。
        delta_std = 1.0
    return {"delta_mean": delta_mean, "delta_std": delta_std}


def standardize_delta(delta_values: np.ndarray, delta_scaler: dict[str, float]) -> np.ndarray:
    """把摄氏度尺度的 delta_T 标准化，作为残差 LSTM 的训练标签。"""

    # 返回 float32 是为了与 DataLoader/TensorDataset 中的模型输入类型保持一致。
    return ((delta_values - delta_scaler["delta_mean"]) / delta_scaler["delta_std"]).astype(np.float32)


def inverse_delta(values: np.ndarray, delta_scaler: dict[str, float]) -> np.ndarray:
    """把残差模型输出从标准化尺度还原为摄氏度变化量。"""

    # 反标准化公式与普通目标一致：delta = z * delta_std + delta_mean。
    return values * delta_scaler["delta_std"] + delta_scaler["delta_mean"]


def fit_delta_calibration(delta_true: np.ndarray, delta_pred: np.ndarray) -> dict[str, float | str]:
    """在验证集上选择残差校准方式，减少残差模型偏移带来的误差。"""

    # raw 保留模型原始残差预测；zero 等价于完全退回朴素 last-value 基线。
    candidates: list[dict[str, float | str]] = [
        # raw: 不做校准，直接使用残差模型输出。
        {"name": "raw", "intercept": 0.0, "slope": 1.0},
        # zero: 强制残差为 0，最终预测等于 last observed temperature。
        {"name": "zero", "intercept": 0.0, "slope": 0.0},
    ]

    # 如果预测残差几乎没有变化，就不适合拟合线性校准斜率。
    pred_var = float(np.var(delta_pred))
    if pred_var > 1e-12:
        # 当预测残差有足够变化时，拟合一个一元线性校准：true ~= intercept + slope * pred。
        # slope = cov(pred, true) / var(pred)，是最小二乘一元线性回归的闭式解。
        slope = float(np.cov(delta_pred, delta_true, ddof=0)[0, 1] / pred_var)

        # intercept 让校准后的残差均值尽量贴近验证集真实残差均值。
        intercept = float(np.mean(delta_true) - slope * np.mean(delta_pred))

        # 将线性校准作为第三个候选方案，与 raw/zero 一起比较。
        candidates.append({"name": "linear_validation_calibration", "intercept": intercept, "slope": slope})

    best: dict[str, float | str] | None = None
    for candidate in candidates:
        # 用验证集 delta MSE 选择 raw、zero 或 linear calibration 中最优的一种。
        adjusted = float(candidate["intercept"]) + float(candidate["slope"]) * delta_pred

        # 只比较 delta 的 MSE，因为最终温度 = last_value + delta。
        val_mse = float(np.mean((adjusted - delta_true) ** 2))

        # 把该候选方案在验证集上的误差也保存下来，便于写入 summary。
        candidate["validation_delta_mse"] = val_mse

        # 保留验证集 MSE 最低的候选校准方式。
        if best is None or val_mse < float(best["validation_delta_mse"]):
            best = candidate

    # 理论上 candidates 至少包含 raw 和 zero，因此 best 一定不为 None。
    assert best is not None
    return best


def apply_delta_calibration(delta_pred: np.ndarray, calibration: dict[str, float | str]) -> np.ndarray:
    """按照验证集选出的校准参数修正测试集残差预测。"""

    # 测试集只能使用验证集上已经选定的 intercept 和 slope，不能再看测试标签。
    return float(calibration["intercept"]) + float(calibration["slope"]) * delta_pred


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """计算回归任务常用指标：MSE、MAE 和 R2。"""

    # MSE 对大误差更敏感，单位是摄氏度平方。
    mse = float(np.mean((y_pred - y_true) ** 2))

    # MAE 是平均绝对误差，单位仍是摄氏度，更直观。
    mae = float(np.mean(np.abs(y_pred - y_true)))

    # ss_res 是预测残差平方和。
    ss_res = float(np.sum((y_true - y_pred) ** 2))

    # ss_tot 是真实值相对其均值的总平方和。
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))

    # R2 表示模型相对“总预测均值”的解释能力，越接近 1 越好。
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"MSE": mse, "MAE": mae, "R2": float(r2)}


def plot_temperature(df: pd.DataFrame, path: Path) -> None:
    """绘制完整清洗后温度序列，便于观察整体趋势和异常波动。"""

    plt.figure(figsize=(12, 4.8))
    plt.plot(df[DATE_COL], df[TARGET_COL], linewidth=0.8)
    plt.xlabel("Time")
    plt.ylabel("T (degC)")
    plt.title("Temperature over time")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_feature_corr(corr: pd.Series, feature_cols: list[str], path: Path) -> None:
    """绘制入选特征与目标温度的相关系数条形图。"""

    values = corr.loc[feature_cols].sort_values(key=lambda s: s.abs())
    colors = ["#4f81bd" if v >= 0 else "#c0504d" for v in values]
    plt.figure(figsize=(8, max(4, 0.35 * len(values))))
    plt.barh(values.index, values.values, color=colors)
    plt.xlabel("Pearson correlation with T (degC)")
    plt.title("Selected feature correlation")
    plt.xlim(-1.05, 1.05)
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_corr_heatmap(corr_matrix: pd.DataFrame, path: Path) -> None:
    """绘制入选特征之间的相关性热力图，辅助判断特征冗余程度。"""

    plt.figure(figsize=(10, 8))
    im = plt.imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(len(corr_matrix.columns)), corr_matrix.columns, rotation=75, ha="right", fontsize=8)
    plt.yticks(range(len(corr_matrix.index)), corr_matrix.index, fontsize=8)
    plt.title("Selected feature correlation heatmap")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_tuning(df: pd.DataFrame, path: Path) -> None:
    """把不同超参数组合的最佳验证 MSE 可视化，方便查看调参结果。"""

    ordered = df.sort_values("best_val_mse")
    plt.figure(figsize=(11, max(4, 0.42 * len(ordered))))
    plt.barh(ordered["config"], ordered["best_val_mse"], color="#4f81bd")
    plt.gca().invert_yaxis()
    plt.xlabel("Best validation MSE on standardized target")
    plt.title("Hyperparameter tuning results")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_losses(histories: dict[str, list[dict[str, float]]], path: Path) -> None:
    """绘制所有模型的训练/验证损失曲线，用于检查收敛和过拟合。"""

    plt.figure(figsize=(10, 5.5))
    for name, hist in histories.items():
        epochs = [row["epoch"] for row in hist]
        if "train_loss" in hist[0]:
            # 点预测模型记录 MSE；概率模型记录 NLL，因此这里按字段区分。
            plt.plot(epochs, [row["train_loss"] for row in hist], label=f"{name} train")
            plt.plot(epochs, [row["val_loss"] for row in hist], "--", label=f"{name} val")
        else:
            plt.plot(epochs, [row["train_nll"] for row in hist], label=f"{name} train NLL")
            plt.plot(epochs, [row["val_nll"] for row in hist], "--", label=f"{name} val NLL")
    plt.xlabel("Epoch")
    plt.ylabel("Loss on standardized target")
    plt.title("Training and validation curves")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_predictions(
    times: np.ndarray,
    y_true: np.ndarray,
    pred_map: dict[str, np.ndarray],
    path: Path,
    points: int,
    seed: int,
) -> dict[str, int]:
    """随机选择测试集中的一段连续区间，绘制真实值和各模型预测值对比。"""

    rng = np.random.default_rng(seed)
    max_start = max(0, len(y_true) - points)
    start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
    end = min(start + points, len(y_true))
    x_axis = pd.to_datetime(times[start:end])

    plt.figure(figsize=(12, 5.5))
    plt.plot(x_axis, y_true[start:end], label="True T (degC)", linewidth=2.1)
    for name, pred in pred_map.items():
        plt.plot(x_axis, pred[start:end], label=name, alpha=0.9)
    plt.xlabel("Time")
    plt.ylabel("T (degC)")
    plt.title(f"Test prediction comparison ({end - start} continuous points)")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
    return {"start": start, "end": end}


def plot_prob_interval(
    times: np.ndarray,
    y_true: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    path: Path,
    start: int,
    end: int,
) -> None:
    """绘制概率模型的均值预测和 95% 预测区间。"""

    x_axis = pd.to_datetime(times[start:end])
    y = y_true[start:end]
    mu = mean[start:end]
    sigma = std[start:end]
    lower = mu - 1.96 * sigma
    upper = mu + 1.96 * sigma

    plt.figure(figsize=(12, 5.5))
    plt.plot(x_axis, y, label="True T (degC)", linewidth=2)
    plt.plot(x_axis, mu, label="ProbLSTM mean", color="#ed7d31")
    plt.fill_between(x_axis, lower, upper, color="#ed7d31", alpha=0.25, label="95% interval")
    plt.xlabel("Time")
    plt.ylabel("T (degC)")
    plt.title("Probabilistic prediction interval")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_attention(model: AttentionLSTMRegressor, x_test: np.ndarray, path: Path, device: torch.device, samples: int) -> None:
    """绘制注意力权重热力图，展示模型更关注历史窗口中的哪些时间步。"""

    model.eval()
    sample_count = min(samples, len(x_test))
    if sample_count <= 0:
        return
    with torch.no_grad():
        xb = torch.from_numpy(x_test[:sample_count]).to(device)
        _, weights = model(xb, return_attention=True)
        attn = weights.detach().cpu().numpy()

    plt.figure(figsize=(10, max(4, sample_count * 0.08)))
    im = plt.imshow(attn, aspect="auto", cmap="viridis")
    plt.colorbar(im, label="Attention weight")
    plt.xlabel("Look-back step in window: old -> recent")
    plt.ylabel("Test sample index")
    plt.title("Attention weights")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def run_tuning(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    scaler: dict[str, object],
    model_configs: list[ModelConfig],
    cfg: TrainConfig,
    device: torch.device,
    output_dir: Path,
    quick: bool,
) -> tuple[ModelConfig, pd.DataFrame]:
    """遍历候选 LSTM 超参数组合，用验证集 MSE 选择最佳结构。"""

    if quick:
        # 快速模式只跑第一组配置，主要用于检查代码能否端到端执行。
        model_configs = model_configs[:1]

    # rows 用于收集每组超参数的验证结果，最后转换成 DataFrame。
    rows: list[dict[str, object]] = []
    print("\n========== Hyperparameter tuning ==========")

    # enumerate 从 1 开始，打印日志时更符合“第几组/总共几组”的阅读习惯。
    for index, model_cfg in enumerate(model_configs, start=1):
        print(f"\nTuning {index}/{len(model_configs)}: {model_cfg.label()}")

        # 不同 window_size 会改变样本切片方式，因此每组配置都重新构造窗口数据。
        x_train, y_train, _ = make_windows(train_df, feature_cols, scaler, model_cfg.window_size)
        x_val, y_val, _ = make_windows(val_df, feature_cols, scaler, model_cfg.window_size)

        # 调参阶段训练集需要 shuffle，验证集保持时间顺序即可。
        train_loader = make_loader(x_train, y_train, cfg.batch_size, shuffle=True)
        val_loader = make_loader(x_val, y_val, cfg.batch_size, shuffle=False)

        # 每组超参数都新建一个 Attention LSTM，保证各组训练互不影响。
        model = AttentionLSTMRegressor(
            input_dim=len(feature_cols),
            hidden_size=model_cfg.hidden_size,
            num_layers=model_cfg.num_layers,
            dropout=cfg.dropout,
        )

        # 用较少 epoch 训练当前配置，比较验证集 MSE。
        _, hist, best_val = train_point_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            device=device,
            name=f"Tune-{model_cfg.label()}",
            max_epochs=1 if quick else cfg.tune_epochs,
            patience=1 if quick else cfg.tune_patience,
        )

        # 从训练历史中找出验证损失最低的 epoch。
        best_epoch = min(hist, key=lambda row: row["val_loss"])["epoch"]

        # 保存本组超参数的验证结果，后续统一写入 CSV 并绘图。
        rows.append(
            {
                "config": model_cfg.label(),
                "window_size": model_cfg.window_size,
                "hidden_size": model_cfg.hidden_size,
                "num_layers": model_cfg.num_layers,
                "best_epoch": int(best_epoch),
                "best_val_mse": float(best_val),
            }
        )

    # 按验证 MSE 升序排序，第一行就是最优超参数组合。
    result_df = pd.DataFrame(rows).sort_values("best_val_mse").reset_index(drop=True)

    # 保存调参表，方便报告中列出不同组合的表现。
    result_df.to_csv(output_dir / "hyperparameter_tuning_results.csv", index=False)

    # 同时保存一张调参结果条形图。
    plot_tuning(result_df, output_dir / "hyperparameter_tuning.png")

    # 取排序后的第一行作为最佳配置。
    best = result_df.iloc[0]

    # 重新封装为 ModelConfig，后续最终训练统一使用这个配置对象。
    best_cfg = ModelConfig(
        window_size=int(best["window_size"]),
        hidden_size=int(best["hidden_size"]),
        num_layers=int(best["num_layers"]),
    )
    print(f"\nBest config: {best_cfg.label()} | val_mse={best['best_val_mse']:.6f}")
    return best_cfg, result_df


def build_parser() -> argparse.ArgumentParser:
    """定义命令行参数，使脚本既可默认运行，也可灵活调整数据路径和训练超参数。"""

    # argparse 负责解析命令行参数，例如 --quick、--data、--final-epochs。
    parser = argparse.ArgumentParser(description="PyTorch weather time-series forecasting.")

    # 指定数据文件路径；默认读取脚本同目录下的 weather.csv。
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="weather.csv 路径")

    # 指定输出目录；模型、图表、指标和 CSV 都保存到这里。
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="输出目录")

    # 控制保留多少个与目标温度相关性最高的特征。
    parser.add_argument("--top-features", type=int, default=12, help="选择相关性最高的特征数，<=0 表示全部")

    # 默认不使用 OT；用户加上此参数时才把 OT 纳入候选特征。
    parser.add_argument("--include-ot", action="store_true", help="是否把 OT 列纳入特征候选")

    # 以下参数控制训练过程和模型复杂度。
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--final-epochs", type=int, default=30)
    parser.add_argument("--tune-epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--tune-patience", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)

    # 下面三个参数可以传入逗号分隔列表，用于形成超参数网格。
    parser.add_argument("--window-sizes", type=parse_int_list, default=[36, 24, 48])
    parser.add_argument("--hidden-sizes", type=parse_int_list, default=[32, 64])
    parser.add_argument("--num-layers", type=parse_int_list, default=[1, 2])

    # 作业基础要求指定滑动窗口长度为 36，因此最终训练默认固定使用 window_size=36。
    # 调参仍会比较 window_sizes 中的多个窗口长度，并报告全局最佳配置。
    parser.add_argument("--final-window-size", type=int, default=36, help="最终训练使用的窗口长度，默认按作业要求固定为 36")

    # 可选工程特征开关，默认关闭，用户可通过命令行显式开启。
    parser.add_argument("--add-time-features", action="store_true", help="Add hour/day-of-year cyclical features from date.")
    parser.add_argument("--add-wind-direction-features", action="store_true", help="Add wd_sin and wd_cos from wd (deg) when available.")

    # quick 模式只用于快速验证流程，正式实验建议不加该参数。
    parser.add_argument("--quick", action="store_true", help="快速测试模式")
    return parser


def main() -> None:
    """脚本主入口：完成数据处理、调参、训练、评估和结果保存。"""

    # 解析命令行参数；如果用户不传参数，则使用 build_parser 中定义的默认值。
    args = build_parser().parse_args()

    # 在所有随机操作前固定种子，保证实验尽量可复现。
    set_seed(args.seed)

    # 去重后的调参窗口列表；dict.fromkeys 可以保留用户传入的顺序。
    window_sizes = list(dict.fromkeys(args.window_sizes))

    # 作业要求最终窗口为 36；若用户自定义 window-sizes 时漏掉该值，这里自动补进去。
    if args.final_window_size not in window_sizes:
        window_sizes.insert(0, args.final_window_size)

    # 创建输出目录；如果目录已存在，只覆盖同名结果文件，不删除旧目录。
    # resolve() 转成绝对路径，日志中显示更清楚。
    output_dir = args.output_dir.resolve()

    # 记录输出目录是否已经存在，用于提醒用户可能覆盖同名结果文件。
    output_dir_exists = output_dir.exists()

    # parents=True 允许自动创建多级目录，exist_ok=True 表示目录已存在也不报错。
    output_dir.mkdir(parents=True, exist_ok=True)

    # 将命令行参数整理成两个配置对象，后续函数只依赖配置对象而不直接依赖 args。
    data_cfg = DataConfig(
        # top_features 控制相关性筛选后保留的输入特征数量。
        top_features=args.top_features,
        # include_ot 决定是否把 OT 列纳入候选输入特征。
        include_ot=args.include_ot,
        # add_time_features 决定是否增加小时/年周期 sin-cos 特征。
        add_time_features=args.add_time_features,
        # add_wind_direction_features 决定是否增加风向 sin-cos 特征。
        add_wind_direction_features=args.add_wind_direction_features,
    )
    train_cfg = TrainConfig(
        # batch_size 直接来自命令行参数。
        batch_size=args.batch_size,
        # quick 模式把最终训练轮数缩短到 2，便于快速检查。
        final_epochs=2 if args.quick else args.final_epochs,
        # quick 模式调参阶段只训练 1 轮。
        tune_epochs=1 if args.quick else args.tune_epochs,
        # quick 模式早停耐心也缩短为 1。
        patience=1 if args.quick else args.patience,
        tune_patience=1 if args.quick else args.tune_patience,
        # 学习率传入 Adam 优化器。
        learning_rate=args.lr,
        # 权重衰减传入 Adam 优化器。
        weight_decay=args.weight_decay,
        # dropout 同时用于 LSTM 层间和回归头。
        dropout=args.dropout,
        # seed 保存到配置中，后续绘图随机选区也会使用。
        seed=args.seed,
    )

    # 优先使用 GPU；没有 CUDA 时自动退回 CPU，保证普通电脑也能直接运行。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n========== Run configuration ==========")
    print(f"Current data path: {args.data.resolve()}")
    print(f"Current output dir: {output_dir}")
    print(f"Current tuning window sizes: {window_sizes}")
    print(f"Current final window size: {args.final_window_size}")
    print(f"Current hidden sizes: {args.hidden_sizes}")
    print(f"Current num layers: {args.num_layers}")
    print(f"Current add time features: {args.add_time_features}")
    print(f"Current add wind direction features: {args.add_wind_direction_features}")
    print(f"Current device: {device}")
    if output_dir_exists:
        print("Output dir already exists: same-named output files may be overwritten, but the directory will not be deleted.")

    # 1. 读取原始 CSV，添加可选工程特征，再按时间顺序划分数据集。
    # df 是完整原始数据；numeric_cols 是除 date 外的数值列；load_report 保存读取统计。
    df, numeric_cols, load_report = load_weather_csv(args.data)

    # 根据用户开关决定是否添加时间周期特征或风向周期特征。
    df, numeric_cols, engineered_feature_cols = add_optional_features(
        df,
        numeric_cols,
        add_time_features=args.add_time_features,
        add_wind_direction_features=args.add_wind_direction_features,
    )

    # 如果实际添加了工程特征，就在控制台打印出来，方便核对。
    if engineered_feature_cols:
        print(f"Added engineered features: {engineered_feature_cols}")

    # 先划分再清洗，可以避免插值或填补时把未来测试信息带入训练集。
    train_df, val_df, test_df = split_by_time_order(df, data_cfg.train_ratio, data_cfg.val_ratio)

    # 2. 缺失值处理只使用训练集统计量，避免验证集和测试集泄漏。
    train_df, val_df, test_df, train_medians, missing_report = clean_splits(
        train_df,
        val_df,
        test_df,
        numeric_cols,
    )
    if args.quick:
        # quick 模式缩短数据量和训练轮数，适合先检查依赖、数据路径和完整流程。
        # 为了能构造窗口，子集长度必须至少大于最大 window_size。
        max_window_size = max(window_sizes)

        # 训练子集最多取 4096 行，同时保证比最大窗口多 512 行。
        train_limit = min(len(train_df), max(max_window_size + 512, 4096))

        # 验证子集最多取 1024 行，同时保证比最大窗口多 256 行。
        val_limit = min(len(val_df), max(max_window_size + 256, 1024))

        # 测试子集也最多取 1024 行，便于快速完成预测和绘图。
        test_limit = min(len(test_df), max(max_window_size + 256, 1024))

        # 保持时间顺序取前若干行，不随机抽样，仍然符合时间序列评估方式。
        train_df = train_df.iloc[:train_limit].copy()
        val_df = val_df.iloc[:val_limit].copy()
        test_df = test_df.iloc[:test_limit].copy()
        print(
            "Quick mode enabled: using time-ordered subset rows "
            f"train/validation/test={len(train_df)}/{len(val_df)}/{len(test_df)}."
        )

    # 3. 根据训练集相关性选择输入特征，并拟合标准化参数。
    # feature_cols 是最终进入模型的特征列；target_corr 保存所有候选列相关性。
    feature_cols, target_corr = select_features(
        train_df,
        numeric_cols,
        top_features=data_cfg.top_features,
        include_ot=data_cfg.include_ot,
        always_include=engineered_feature_cols,
    )

    # scaler 保存训练集特征和目标的均值/标准差，训练、验证、测试共用这一套参数。
    scaler = fit_scaler(train_df, feature_cols)

    print(f"Selected features ({len(feature_cols)}): {feature_cols}")
    print(f"Train/Val/Test rows: {len(train_df)}/{len(val_df)}/{len(test_df)}")

    # 4. 保存数据探索图和相关性结果，作为实验报告可引用的中间产物。
    # concat 只用于画完整时间序列图，不参与训练或测试指标计算。
    clean_all = pd.concat([train_df, val_df, test_df], axis=0).reset_index(drop=True)

    # 保存温度随时间变化曲线。
    plot_temperature(clean_all, output_dir / "temperature_over_time.png")

    # 保存所有候选特征与目标温度的相关性表。
    target_corr.rename("corr_with_T_degC").to_csv(output_dir / "feature_correlation.csv")

    # 保存入选特征相关性条形图。
    plot_feature_corr(target_corr, feature_cols, output_dir / "selected_feature_correlation.png")

    # 计算入选特征之间的相关性矩阵，观察是否存在高度共线特征。
    corr_matrix = train_df[feature_cols].corr(numeric_only=True)

    # 相关性矩阵保存为 CSV，便于报告引用具体数值。
    corr_matrix.to_csv(output_dir / "selected_feature_correlation_matrix.csv")

    # 相关性矩阵也保存成热力图，便于直观查看。
    plot_corr_heatmap(corr_matrix, output_dir / "selected_feature_correlation_heatmap.png")

    # 5. 组合待搜索的 LSTM 窗口长度、隐藏层大小和层数。
    # itertools.product 会生成 window_size、hidden_size、num_layers 的笛卡尔积。
    model_configs = [
        ModelConfig(window_size=w, hidden_size=h, num_layers=n)
        for w, h, n in itertools.product(window_sizes, args.hidden_sizes, args.num_layers)
    ]

    # run_tuning 返回验证集 MSE 最低的配置，以及完整调参结果表。
    best_cfg, tuning_df = run_tuning(
        train_df=train_df,
        val_df=val_df,
        feature_cols=feature_cols,
        scaler=scaler,
        model_configs=model_configs,
        cfg=train_cfg,
        device=device,
        output_dir=output_dir,
        quick=args.quick,
    )

    # 从调参结果中筛选最终窗口长度对应的配置。
    final_window_rows = tuning_df[tuning_df["window_size"] == args.final_window_size]

    # 理论上前面已经把 final_window_size 自动加入调参列表；若这里为空，说明配置构造异常。
    if final_window_rows.empty:
        raise ValueError(f"调参结果中没有 window_size={args.final_window_size} 的配置。")

    # 在固定窗口长度 36 的前提下，选择验证集 MSE 最低的 hidden_size 和 num_layers。
    final_row = final_window_rows.sort_values("best_val_mse").iloc[0]

    # final_cfg 是最终训练真正使用的配置；它满足作业基础要求 window_size=36。
    final_cfg = ModelConfig(
        window_size=int(final_row["window_size"]),
        hidden_size=int(final_row["hidden_size"]),
        num_layers=int(final_row["num_layers"]),
    )

    # best_cfg 是调参全局最优配置，final_cfg 是按作业要求固定窗口后的最终训练配置。
    print(
        f"Final training config required by assignment: {final_cfg.label()} "
        f"| val_mse={final_row['best_val_mse']:.6f}"
    )

    # 6. 使用最终窗口长度重新构造最终训练、验证、测试样本。
    # x_train 形状为 [训练样本数, final_window_size, 特征数]。
    x_train, y_train, _ = make_windows(train_df, feature_cols, scaler, final_cfg.window_size)

    # x_val/y_val 用于最终模型早停和残差校准。
    x_val, y_val, _ = make_windows(val_df, feature_cols, scaler, final_cfg.window_size)

    # x_test/y_test/test_times 用于最终测试指标、图表和预测 CSV。
    x_test, y_test, test_times = make_windows(test_df, feature_cols, scaler, final_cfg.window_size)

    # 训练 loader 开启 shuffle，提高 SGD/Adam 每轮训练的随机性。
    train_loader = make_loader(x_train, y_train, train_cfg.batch_size, shuffle=True)

    # 验证 loader 不打乱顺序，因为评估不需要随机性。
    val_loader = make_loader(x_val, y_val, train_cfg.batch_size, shuffle=False)

    # 测试 loader 必须保持顺序，保证预测结果能与 test_times 一一对应。
    test_loader = make_loader(x_test, y_test, train_cfg.batch_size, shuffle=False)

    # 7. 构造残差学习目标：预测下一步温度相对窗口最后温度的变化量。
    # train_delta 是训练集真实 delta_T，单位为摄氏度。
    train_delta = compute_delta_celsius(x_train, y_train, feature_cols, scaler)

    # val_delta 用于残差模型验证和最终校准。
    val_delta = compute_delta_celsius(x_val, y_val, feature_cols, scaler)

    # test_delta 主要用于保持流程一致和可能的后续分析。
    test_delta = compute_delta_celsius(x_test, y_test, feature_cols, scaler)

    # delta_scaler 只使用训练集 delta 拟合，避免验证/测试信息泄漏。
    delta_scaler = fit_delta_scaler(train_delta)

    # 残差模型训练标签使用标准化后的 delta。
    y_train_delta = standardize_delta(train_delta, delta_scaler)
    y_val_delta = standardize_delta(val_delta, delta_scaler)
    y_test_delta = standardize_delta(test_delta, delta_scaler)

    # 残差模型的输入 x 与普通模型相同，只是标签从绝对温度变成 delta_T。
    residual_train_loader = make_loader(x_train, y_train_delta, train_cfg.batch_size, shuffle=True)
    residual_val_loader = make_loader(x_val, y_val_delta, train_cfg.batch_size, shuffle=False)
    residual_test_loader = make_loader(x_test, y_test_delta, train_cfg.batch_size, shuffle=False)

    # 8. 训练最终模型：主 Attention LSTM、MLP 基线、概率 LSTM 和残差 Attention LSTM。
    print("\n========== Final Attention LSTM ==========")

    # 主模型：LSTM 提取时序特征，Attention 聚合窗口信息，回归头输出下一步温度。
    attn_lstm = AttentionLSTMRegressor(len(feature_cols), final_cfg.hidden_size, final_cfg.num_layers, train_cfg.dropout)
    attn_lstm, attn_hist, _ = train_point_model(
        attn_lstm,
        train_loader,
        val_loader,
        train_cfg,
        device,
        "AttentionLSTM",
        train_cfg.final_epochs,
        train_cfg.patience,
    )

    print("\n========== MLP Baseline ==========")

    # MLP 基线：不使用 LSTM，只把窗口展平，用于比较时序结构是否带来提升。
    mlp = MLPBaseline(len(feature_cols), final_cfg.window_size, train_cfg.dropout)
    mlp, mlp_hist, _ = train_point_model(
        mlp,
        train_loader,
        val_loader,
        train_cfg,
        device,
        "MLPBaseline",
        train_cfg.final_epochs,
        train_cfg.patience,
    )

    print("\n========== Probabilistic LSTM ==========")

    # 概率模型：输出均值和方差，可生成 95% 预测区间。
    prob_lstm = ProbabilisticAttentionLSTM(len(feature_cols), final_cfg.hidden_size, final_cfg.num_layers, train_cfg.dropout)
    prob_lstm, prob_hist, prob_test_placeholder = train_prob_model(
        prob_lstm,
        train_loader,
        val_loader,
        train_cfg,
        device,
        train_cfg.final_epochs,
        train_cfg.patience,
    )

    print("\n========== Residual Attention LSTM ==========")

    # 残差模型：预测 delta_T，最终结果会与 naive last-value 基线相加。
    residual_lstm = ResidualAttentionLSTM(len(feature_cols), final_cfg.hidden_size, final_cfg.num_layers, train_cfg.dropout)
    residual_lstm, residual_hist, _ = train_point_model(
        residual_lstm,
        residual_train_loader,
        residual_val_loader,
        train_cfg,
        device,
        "ResidualAttentionLSTM",
        train_cfg.final_epochs,
        train_cfg.patience,
    )

    histories = {
        # 主模型训练曲线。
        "attention_lstm": attn_hist,
        # MLP 基线训练曲线。
        "mlp_baseline": mlp_hist,
        # 概率模型训练曲线。
        "prob_lstm": prob_hist,
        # 残差模型训练曲线。
        "residual_attention_lstm": residual_hist,
    }

    # 将每个模型的训练历史分别保存为 CSV。
    for name, hist in histories.items():
        pd.DataFrame(hist).to_csv(output_dir / f"{name}_history.csv", index=False)

    # 将所有训练/验证曲线画在同一张图中，便于横向比较。
    plot_losses(histories, output_dir / "loss_curves.png")

    # 9. 在测试集上预测，并把标准化输出还原为摄氏度。
    # AttentionLSTM 的输出仍是标准化温度。
    attn_scaled, _ = predict_point(attn_lstm, test_loader, device)

    # MLPBaseline 的输出仍是标准化温度。
    mlp_scaled, _ = predict_point(mlp, test_loader, device)

    # 概率模型返回标准化均值和标准化 log variance。
    prob_mean_scaled, prob_log_var, _ = predict_prob(prob_lstm, test_loader, device)

    # 残差模型在验证集上的输出，用于拟合残差校准参数。
    residual_val_delta_scaled, _ = predict_point(residual_lstm, residual_val_loader, device)

    # 残差模型在测试集上的输出，用于最终残差预测。
    residual_test_delta_scaled, _ = predict_point(residual_lstm, residual_test_loader, device)

    # y_true 是测试集真实温度，已从标准化尺度还原为摄氏度。
    y_true = inverse_target(y_test, scaler)

    # 主模型预测温度还原为摄氏度。
    attn_pred = inverse_target(attn_scaled, scaler)

    # MLP 基线预测温度还原为摄氏度。
    mlp_pred = inverse_target(mlp_scaled, scaler)

    # 概率模型均值预测还原为摄氏度。
    prob_mean = inverse_target(prob_mean_scaled, scaler)

    # log_var 先 exp 得到方差，再 sqrt 得到标准差，最后还原到摄氏度尺度。
    prob_std = inverse_std(np.sqrt(np.exp(prob_log_var)), scaler)

    # 朴素基线不训练模型，只使用窗口最后一个温度预测下一时刻。
    naive_baseline = NaiveLastValueBaseline(feature_cols, scaler)

    # naive_pred 是朴素基线在测试集上的摄氏度预测。
    naive_pred = naive_baseline.predict_celsius(x_test)

    # 验证集残差预测从标准化 delta 还原到摄氏度 delta。
    residual_val_delta_raw = inverse_delta(residual_val_delta_scaled, delta_scaler)

    # 测试集残差预测从标准化 delta 还原到摄氏度 delta。
    residual_test_delta_raw = inverse_delta(residual_test_delta_scaled, delta_scaler)

    # 在验证集上选择 raw/zero/linear 三种残差校准方式中的最优方案。
    residual_delta_calibration = fit_delta_calibration(val_delta, residual_val_delta_raw)

    # 将验证集选出的校准方式应用到测试集残差预测。
    residual_delta_pred = apply_delta_calibration(residual_test_delta_raw, residual_delta_calibration)

    # 残差最终预测 = 朴素 last-value 预测 + 校准后的 delta_T。
    residual_pred = naive_pred + residual_delta_pred

    # 10. 计算原始摄氏度尺度上的测试指标，便于解释模型误差。
    test_metrics = {
        # 主 Attention LSTM 的测试指标。
        "AttentionLSTM": metrics(y_true, attn_pred),
        # MLP 基线的测试指标。
        "MLPBaseline": metrics(y_true, mlp_pred),
        # 概率模型均值预测的测试指标。
        "ProbLSTM_mean": metrics(y_true, prob_mean),
        # 不训练的 last-value 基线指标。
        "NaiveLastValueBaseline": metrics(y_true, naive_pred),
        # 残差模型加 last-value 后的指标。
        "ResidualAttentionLSTM": metrics(y_true, residual_pred),
    }

    # 概率模型额外报告标准化尺度上的 NLL，用于评价不确定性估计。
    prob_test_nll = eval_prob_nll(prob_lstm, test_loader, device)

    # 11. 输出预测曲线、概率区间和注意力热力图。
    # segment 记录预测对比图选择的测试区间，概率区间图沿用同一段，便于对照。
    segment = plot_predictions(
        test_times,
        y_true,
        {
            "AttentionLSTM": attn_pred,
            "MLPBaseline": mlp_pred,
            "ProbLSTM mean": prob_mean,
            "NaiveLastValueBaseline": naive_pred,
            "ResidualAttentionLSTM": residual_pred,
        },
        output_dir / "test_prediction_comparison.png",
        train_cfg.prediction_plot_points,
        train_cfg.seed,
    )

    # 画概率模型的 95% 预测区间。
    plot_prob_interval(
        test_times,
        y_true,
        prob_mean,
        prob_std,
        output_dir / "probabilistic_prediction_interval.png",
        segment["start"],
        segment["end"],
    )

    # 画主 Attention LSTM 在测试样本上的时间步注意力权重。
    plot_attention(
        attn_lstm,
        x_test,
        output_dir / "attention_heatmap.png",
        device,
        train_cfg.attention_plot_samples,
    )

    # 12. 保存逐样本预测结果，便于后续制表、画图或人工检查误差点。
    pd.DataFrame(
        {
            # 每一行对应一个测试标签的时间戳。
            "date": pd.to_datetime(test_times),
            # 测试集真实温度。
            "true_T_degC": y_true,
            # 主 Attention LSTM 预测温度。
            "AttentionLSTM_pred_T_degC": attn_pred,
            # MLP 基线预测温度。
            "MLPBaseline_pred_T_degC": mlp_pred,
            # 概率 LSTM 均值预测温度。
            "ProbLSTM_mean_T_degC": prob_mean,
            # last-value 朴素基线预测温度。
            "NaiveLastValueBaseline_pred_T_degC": naive_pred,
            # 残差 Attention LSTM 最终预测温度。
            "ResidualAttentionLSTM_pred_T_degC": residual_pred,
            # 概率 LSTM 预测标准差。
            "ProbLSTM_std_T_degC": prob_std,
            # 正态分布近似下的 95% 下界。
            "ProbLSTM_lower95_T_degC": prob_mean - 1.96 * prob_std,
            # 正态分布近似下的 95% 上界。
            "ProbLSTM_upper95_T_degC": prob_mean + 1.96 * prob_std,
        }
    ).to_csv(output_dir / "test_predictions.csv", index=False)

    # 13. 保存各模型权重和推理所需的配置、特征列、标准化参数。
    # 保存主 Attention LSTM；重新加载时需要同样的模型结构、特征列和 scaler。
    torch.save(
        {
            "model_name": "AttentionLSTMRegressor",
            "state_dict": attn_lstm.state_dict(),
            "model_config": asdict(final_cfg),
            "feature_columns": feature_cols,
            "scaler": scaler,
        },
        output_dir / "best_attention_lstm.pt",
    )

    # 保存 MLP 基线模型。
    torch.save(
        {
            "model_name": "MLPBaseline",
            "state_dict": mlp.state_dict(),
            "model_config": asdict(final_cfg),
            "feature_columns": feature_cols,
            "scaler": scaler,
        },
        output_dir / "best_mlp_baseline.pt",
    )

    # 保存概率 LSTM 模型。
    torch.save(
        {
            "model_name": "ProbabilisticAttentionLSTM",
            "state_dict": prob_lstm.state_dict(),
            "model_config": asdict(final_cfg),
            "feature_columns": feature_cols,
            "scaler": scaler,
        },
        output_dir / "best_probabilistic_lstm.pt",
    )

    # 保存残差 LSTM；除普通 scaler 外，还需要 delta_scaler 和校准参数。
    torch.save(
        {
            "model_name": "ResidualAttentionLSTM",
            "state_dict": residual_lstm.state_dict(),
            "model_config": asdict(final_cfg),
            "feature_columns": feature_cols,
            "scaler": scaler,
            "delta_scaler": delta_scaler,
            "delta_calibration": residual_delta_calibration,
        },
        output_dir / "best_residual_attention_lstm.pt",
    )

    # 14. 汇总本次实验的关键配置、数据统计、超参数和测试指标。
    summary = {
        # 明确记录使用的深度学习框架。
        "framework": "PyTorch",
        # 任务描述，便于单独查看 json 时理解实验目标。
        "task": "Past multivariate weather sequence -> next-step T (degC)",
        # 本次运行读取的数据路径。
        "data_path": str(args.data),
        # 数据加载阶段统计。
        "load_report": load_report,
        # 缺失值清洗前后统计。
        "missing_report": missing_report,
        # 数据处理配置。
        "data_config": asdict(data_cfg),
        # 训练配置。
        "train_config": asdict(train_cfg),
        # 本次运行使用 CPU 还是 CUDA。
        "device": str(device),
        # 最终进入模型的特征列。
        "feature_columns": feature_cols,
        # 实际新增并保留的工程特征列。
        "engineered_feature_columns": engineered_feature_cols,
        # 训练集中位数填充值，便于复现实验。
        "train_medians_for_fill": train_medians,
        # 调参过程中验证集选出的全局最佳超参数，可能是 24/36/48 中任意窗口。
        "best_hyperparameter_config_overall": asdict(best_cfg),
        # 最终训练实际使用的配置；默认 window_size=36，以满足作业基础要求。
        "final_training_config": asdict(final_cfg),
        # 明确记录作业要求的最终窗口长度。
        "assignment_required_window_size": int(args.final_window_size),
        # 滑动窗口步长固定为 1，对应 make_windows 中 for i in range(sample_count) 的逐行滑动。
        "window_step": 1,
        # 按时间划分后的行数。
        "split_rows": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        # 构造成滑动窗口后的样本数。
        "windowed_samples": {
            "train": int(len(x_train)),
            "validation": int(len(x_val)),
            "test": int(len(x_test)),
        },
        # 目标温度的标准化参数。
        "target_scaler": {
            "target_mean": float(scaler["target_mean"]),
            "target_std": float(scaler["target_std"]),
        },
        # 残差 delta_T 的标准化参数。
        "residual_delta_scaler": delta_scaler,
        # 验证集选出的残差校准方式和参数。
        "residual_delta_calibration": residual_delta_calibration,
        # 摄氏度尺度上的最终测试指标。
        "test_metrics_original_celsius_scale": test_metrics,
        # 概率模型在标准化目标上的测试 NLL。
        "prob_lstm_test_nll_standardized": float(prob_test_nll),
        # 预测图使用的测试区间。
        "prediction_plot_segment": segment,
    }

    # ensure_ascii=False 保留中文；indent=2 让 json 更易读。
    with (output_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 15. 额外保存模型结构文本，方便提交材料或实验报告引用。
    # model_text 是多行字符串列表，最后用换行符拼成一个 txt 文件。
    model_text = [
        "模型结构说明",
        "==========",
        f"输入特征数：{len(feature_cols)}",
        f"全局最佳调参配置：{best_cfg}",
        f"最终训练配置（按作业要求固定窗口长度）：{final_cfg}",
        "",
        "主模型：LSTM + Attention + MLP regression head",
        str(attn_lstm),
        "",
        "基线模型：MLPBaseline，展平时间窗口后进行回归",
        str(mlp),
        "",
        "概率模型：ProbabilisticAttentionLSTM，输出 mean 和 log variance，损失函数为 Gaussian NLL",
        str(prob_lstm),
        "",
        "ResidualAttentionLSTM: LSTM + Attention model trained on standardized delta_T = next T (degC) - last window T (degC). Final prediction is last_window_T + predicted_delta_T after inverse delta standardization and validation calibration.",
        str(residual_lstm),
        f"Residual delta scaler: {delta_scaler}",
        f"Residual delta calibration: {residual_delta_calibration}",
        "",
        "NaiveLastValueBaseline: no-training baseline. It predicts the next T (degC) as the last observed T (degC) in the input window and inverse-transforms it back to Celsius.",
        repr(naive_baseline),
    ]

    # 保存模型结构和残差校准说明。
    (output_dir / "model_structure.txt").write_text("\n".join(model_text), encoding="utf-8")

    # 控制台打印最终测试指标，用户不用打开文件也能看到主要结果。
    print("\n========== Test metrics on original Celsius scale ==========")
    for model_name, item in test_metrics.items():
        print(f"{model_name}: MSE={item['MSE']:.6f}, MAE={item['MAE']:.6f}, R2={item['R2']:.6f}")
    print(f"ProbLSTM test NLL on standardized target: {prob_test_nll:.6f}")
    print(f"\n所有结果已保存到：{output_dir}")


if __name__ == "__main__":
    main()
