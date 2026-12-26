# Weather Residual-Attention LSTM Forecasting | 残差注意力 LSTM 气象时序预测

[中文说明](#中文说明) | [English](#english)

---

## 中文说明

基于 PyTorch 的多变量气象时间序列单步温度预测项目，系统对比 **ResidualAttentionLSTM**、**AttentionLSTM**、**ProbabilisticAttentionLSTM**、**MLPBaseline** 与强朴素基线 **NaiveLastValueBaseline**。

> **指标来源与复现声明**：下文全部测试指标均**独立复算自历史测试预测输出文件 `test_predictions.csv`（n = 7,869）**，并与存档 `results/metrics_summary.json` 逐项核对一致（6 位小数无偏差）。**本轮（P3-A）未重新执行完整训练**；原始数据集 `weather.csv` 因再分发许可未存档确认，本仓库**不包含** `weather.csv`。

### 1. 项目背景

使用过去 **36 个 10 分钟采样时刻（6 小时）** 的多变量气象观测特征，预测下一时刻（`+10 min`）的气温 `T (degC)`。由于高频气象序列具有极强一阶自相关，本项目重点研究：
- 直接预测绝对温度 vs **残差建模（预测变化量 ΔT = Tₜ₊₁ − Tₜ 并叠加窗口末值）**；
- 严格时间顺序划分与仅训练集统计量隔离；
- 验证集一元线性残差校准对短步预测误差的改善。

### 2. 技术栈

- **框架与库**：Python 3.x、PyTorch、NumPy、Pandas、Matplotlib（见 `requirements.txt`）
- **训练策略**：Adam + `ReduceLROnPlateau` + Early Stopping（`patience=8`）+ 梯度裁剪（`max_norm=1.0`）+ 固定随机种子（`seed=42`）
- **工程接口**：完整 `argparse` CLI 与 Windows 启动脚本 `run_window36_residual_final.bat`

### 3. 技术架构

```mermaid
flowchart LR
    A["weather.csv
(52,696 × 22, 10min)"] --> B["按时间顺序切分
70% / 15% / 15%"]
    B --> C["仅训练集特征筛选
Top-12 + 6 周期/风向特征"]
    C --> D["仅训练集 Z-score 标准化
(fit_scaler)"]
    D --> E["滑动窗口构造
window_size = 36"]
    E --> F["残差目标 ΔT = T(t+1) - T(t)
仅训练集 fit_delta_scaler"]
    F --> G["ResidualAttentionLSTM
LSTM(h=128, L=1) + Attention"]
    G --> H["验证集线性校准
slope=1.0760, intercept=0.0017"]
    H --> I["最终预测 = T(t) + 校准 ΔT
(测试集 n = 7,869)"]
```

- **特征工程（16 维输入）**：训练集皮尔逊相关性 Top-12 原始气象变量（默认排除 `OT`）+ 周期时间特征（`hour_sin/cos`、`dayofyear_sin/cos`）+ 风向环状编码（`wd_sin/cos`）。
- **模型对比结构（详见 `results/model_structure.txt`）**：
  - `ResidualAttentionLSTM`：LSTM + 时间步注意力聚合 + 回归头，输出标准化后的温度变化量 ΔT；
  - `AttentionLSTM`：同构主干，直接预测标准化绝对温度；
  - `ProbabilisticAttentionLSTM`：使用高斯负对数似然（`gaussian_nll`）联合输出均值与不确定性区间（95%）；
  - `MLPBaseline`：展平窗口的非循环对照网络；
  - `NaiveLastValueBaseline`：零训练强基线（直接取窗口最后一个观测温度）。

### 4. 实验结果（测试集 n = 7,869，原始摄氏度尺度）

| 模型 | MSE (℃²) | RMSE (℃) | MAE (℃) | R² | 相对 Naive 基线 MSE 变化 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ResidualAttentionLSTM** | **0.024135** | **0.155355** | **0.105273** | **0.998333** | **-23.22%** |
| NaiveLastValueBaseline（强基线） | 0.031435 | 0.177299 | 0.118018 | 0.997828 | 基准 |
| AttentionLSTM（直接预测） | 0.033769 | 0.183763 | 0.138872 | 0.997667 | +7.42% |
| ProbabilisticAttentionLSTM (mean) | 0.087693 | 0.296130 | 0.233555 | 0.993941 | +178.97% |
| MLPBaseline | 0.214438 | 0.463074 | 0.386760 | 0.985185 | +582.16% |

> **关键结论**：零训练的 `NaiveLastValueBaseline` 已达到 **`R² = 0.997828`**，直接预测绝对温度的 `AttentionLSTM` 反而落后基线 `+7.42%`。通过**残差建模 ΔT + 验证集线性校准**，`ResidualAttentionLSTM` 才真正战胜强基线：**MSE 降低 23.22%，MAE 降低 10.80%**（`R² = 0.998333`）。

#### 实验可视化图表

![Test Prediction Comparison](results/test_prediction_comparison.png)
![Training and Validation Loss Curves](results/loss_curves.png)
![Attention Weights Heatmap](results/attention_heatmap.png)
![Probabilistic Prediction Interval](results/probabilistic_prediction_interval.png)

### 5. 数据泄漏检查与项目局限

| 环节 | 核查结果 |
| :--- | :--- |
| 时间切分（`split_by_time_order`） | 严格 `70% / 15% / 15%` 顺序切分（36,887 / 7,904 / 7,905 行），无随机打乱泄漏 |
| 窗口构造（`make_windows`） | 切分后各自滑窗（36,851 / 7,868 / 7,869 样本），无跨集边界重叠 |
| 特征选择 & 标准化 | `select_features`、`fit_scaler`、`fit_delta_scaler` 均仅在训练集拟合 |
| 残差校准（`fit_delta_calibration`） | 仅在验证集对比 `raw` / `zero` / `linear_validation_calibration` 后应用于测试集 |
| 缺失值插值（**边界提示**） | `clean_splits()` 对验证/测试集分别调用 `interpolate(method="linear", limit_direction="both")`，理论上存在利用集内未来点插补的风险；本次数据中 **`val_nan_before = 0`、`test_nan_before = 0`**（81 个 `-9999` 异常值全部落在训练集），**对本次指标零影响**，若迁移至含测试缺失的新数据建议改用严格前向填充（`ffill`）+ 训练集中位数兜底 |

其他局限：仅覆盖 `+10 min` 单步预测；数据仅覆盖 2020 年单年（单站点）；未开展多种子方差与去校准消融实验。

### 6. 安装与复现步骤

```bash
python -m pip install -r requirements.txt
```

请自行获取 2020 年耶拿气象站 10 分钟观测 CSV 并命名为 `weather.csv` 放入仓库根目录（或用 `--data` 指定路径），然后运行：

```bash
python train_weather_lstm.py ^
  --data weather.csv ^
  --window-sizes 36 ^
  --hidden-sizes 64,128 ^
  --num-layers 1,2 ^
  --final-epochs 50 ^
  --patience 8 ^
  --add-time-features ^
  --add-wind-direction-features ^
  --output-dir weather_window36_residual_results
```

常用参数（已通过 `train_weather_lstm.py --help` 核验）：`--top-features`（默认 12）、`--include-ot`、`--batch-size`、`--lr`、`--weight-decay`、`--dropout`、`--seed`、`--final-window-size`（默认 36）、`--quick`（快速冒烟测试）。Windows 用户亦可使用 `run_window36_residual_final.bat`。

### 7. 个人贡献、第三方来源与授权状态

- **个人贡献**：经本人确认，本项目由本人**独立完成**（无需联合作者署名或授权）。开发过程中使用了 AI 编程辅助完善代码注释与结构组织。
- **第三方依赖与数据集**：依赖 PyTorch、NumPy、Pandas、Matplotlib（不含第三方源码）；`weather.csv` 对应常见的 2020 年耶拿（Jena）气象站 10 分钟公开观测基准（常见于 Max Planck Institute for Biogeochemistry 气象记录及 Autoformer 等公开基准）。因原始再分发许可尚未存档确认，本仓库**不随代码再分发原始 `weather.csv`**。
- **许可证状态**：待本人最终确认授权方式后补充 `LICENSE` 文件。

---

## English

A PyTorch multivariate weather time-series forecasting project comparing **ResidualAttentionLSTM**, **AttentionLSTM**, **ProbabilisticAttentionLSTM**, **MLPBaseline**, and **NaiveLastValueBaseline** for next-step (`+10 min`) air temperature prediction using a 36-step (6-hour) input window.

> **Provenance Notice**: All reported metrics are **independently recomputed from historical `test_predictions.csv` (n = 7,869)** and verified identical to `results/metrics_summary.json`. **No retraining was performed during P3-A packaging.** Raw `weather.csv` is excluded because its redistribution license has not been formally archived.

### Key Findings (Original Celsius Scale, Test Set n = 7,869)

- **ResidualAttentionLSTM**: `MSE = 0.024135`, `RMSE = 0.155355`, `MAE = 0.105273`, **`R² = 0.998333`**
- **NaiveLastValueBaseline** (zero-training persistence): `MSE = 0.031435`, `MAE = 0.118018`, **`R² = 0.997828`**
- **Relative improvement vs. Naive baseline**: **MSE −23.22%**, **MAE −10.80%** (whereas direct-prediction `AttentionLSTM` is **+7.42% worse** in MSE than persistence).
- **Why residual modeling works**: Predicting temperature deltas (ΔT = Tₜ₊₁ − Tₜ) combined with validation-set linear calibration (`slope = 1.076004`, `intercept = 0.001730`) prevents the network from simply lagging behind the previous observation in a strongly autocorrelated 10-minute series.

### Leakage Audit & Limitations

- Chronological split (`70% / 15% / 15%`), train-only feature selection (Top-12 Pearson correlation + 6 cyclical/wind encodings, excluding `OT`), train-only scalers (`fit_scaler`, `fit_delta_scaler`), and validation-only residual calibration prevent test leakage.
- *Caveat*: `clean_splits()` uses bidirectional linear interpolation (`limit_direction="both"`) per split; however, **both validation and test sets had `0` missing values** (`81` `-9999` cells occurred solely in the training set), so historical metrics were unaffected. For new datasets with missing test observations, switch to strict forward-fill (`ffill`) plus training medians.
- Scope is limited to single-step (`+10 min`) prediction on one station-year (2020), single seed (`42`).

### Quick Start

```bash
python -m pip install -r requirements.txt
# Place Jena 2020 10-min weather.csv in repo root (or pass --data <path>)
python train_weather_lstm.py   --data weather.csv --window-sizes 36 --hidden-sizes 64,128 --num-layers 1,2   --final-epochs 50 --patience 8 --add-time-features --add-wind-direction-features   --output-dir weather_window36_residual_results
```

### Authorship, Data Source & License

- Independently authored (AI coding assistance used for comments/structuring).
- Dataset reference: 2020 Jena weather station 10-minute observations (commonly distributed via MPI-BGC / Autoformer benchmarks; not redistributed here).
- `LICENSE`: Pending explicit confirmation before public release.

## 数据格式示例与后续展望 / Data Format & Future Work

- **本地数据准备**：因原始 `weather.csv` 的再分发许可尚未确认，本仓库未包含数据文件。如需复现，请准备包含时间戳与气温/气象特征列（与 `train_weather_lstm.py` 参数对应）的 CSV 文件置于项目根目录后运行脚本。
- **后续展望 / Future Work**：
  - 提供基于公开气象数据集（如 Jena Climate）的自动下载与预处理脚本。
  - 增加 GRU、TCN 与轻量 Transformer 的多步预测对比基线。
  - 补充合成小样本冒烟测试，便于无 GPU 环境快速验证训练流水线。
