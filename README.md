# 计算光刻与版图优化仿真框架

基于Python的掩模图案优化仿真框架，用于计算光刻研究中的算法开发与验证。

## 三种运行方式

三种运行场景共用 `backend/tools/runner.py` 这**同一条执行链路**
（配置 → 成像 → 优化 → 评估 → 分目录落盘），区别只在 case 数量、是否重复计时、产物子目录，
避免 experiment 沦为「只跑一个示例」。统一入口为 `python -m cli`（本地）或对应 compose 服务（Docker）：

| 运行方式 | 用途 | case 数 | 体检 | 随机种子 | 产物目录 |
|----------|------|---------|------|----------|----------|
| **dev** | 日常开发、快速迭代 | 单 case | 软告警，不阻断 | 可不固定 | `results/dev/` |
| **experiment** | 批量实验、结果复现 | 按配置 `experiment.cases` 批量 | 不通过即按类别退出 | 强制固定（默认 42） | `results/experiment/<case>/` |
| **benchmark** | 性能基准比较 | 批量 + `--repeat` 计时 | 不通过即退出 | 固定 | `results/benchmark/<case>/` |

每个 case 落盘 `run_manifest.json`（模式、种子、**配置指纹**、依赖版本、平台、git 版本），
批次再汇总 `summary.csv` 与 `batch_manifest.json`。两台机器对结果时**不再手工判断**：
直接 `python -m cli compare A B` 自动比对两份清单，并归因为 配置 / 环境 / 代码 差异。

## How to Run

推荐用 `make`（本地）或 `docker compose`（容器）。`make help` 可列出全部命令。

### 使用 Docker（推荐，环境完全固定）

```bash
docker compose build                                   # 构建镜像（锁定依赖）

docker compose up dev                                  # 日常开发
docker compose --profile experiment up experiment      # 批量实验（可复现）
docker compose --profile benchmark up benchmark        # 性能基准
docker compose --profile test up test                  # 单元测试
docker compose --profile doctor run --rm doctor        # 运行前体检 / 排障
```

### 本地运行

```bash
cd backend
pip install -r requirements.lock       # 复现实验：安装锁定版本（推荐）
# pip install -r requirements.txt      # 仅日常开发：声明式范围

python -m cli dev                                                  # 日常开发（单 case）
python -m cli experiment --config config/experiment_example.yaml   # 批量实验（多 case）
python -m cli benchmark --config config/experiment_example.yaml --repeat 5  # 性能基准
python -m cli test                     # 单元测试（--cov 输出覆盖率）
python -m cli doctor --manifest        # 运行前体检 + 打印环境指纹
python -m cli compare results/A/case results/B/case   # 跨机器比对两份运行清单
```

批量实验配置见 [config/experiment_example.yaml](backend/config/experiment_example.yaml)：
顶层是基础配置，`experiment.cases` 下每个 case 只写覆盖项，执行引擎自动深合并、
按 case 名分目录落盘，并生成批次 `summary.csv`。

**开跑前逐 case 校验**：批次执行前会对每个 case 的**最终合并配置**逐一校验
（光学参数范围、优化器/指标/图案是否受支持、迭代与学习率是否为正等）。
任一 case 不通过则整批**不执行**，一次性报出所有问题并归类为 `[CONFIG]`（退出码 20），
不会浪费前序 case 的算力，也不会留下半成品产物。

**benchmark 横向对比**：`--repeat N` 会对每个 case 重复计时，产出可直接对比的统计——
控制台打印对齐表格，并写入 `benchmark.csv`（列：`mean_ms / std_ms / min_ms / max_ms / cv_pct`，
其中 `cv_pct` 为变异系数，直观反映耗时波动）。

或使用 Makefile 快捷方式（在项目根目录）：

```bash
make install        # 安装锁定依赖
make dev            # 日常开发
make experiment     # 批量实验
make benchmark      # 性能基准
make test           # 单元测试
make doctor         # 运行前体检
```

## Services

| 服务 | 描述 | 命令 |
|------|------|------|
| dev | 日常开发，运行掩模优化示例 | `docker compose up dev` |
| experiment | 批量实验，强制体检 + 固定种子 + 落盘清单 | `docker compose --profile experiment up experiment` |
| benchmark | 性能基准测试服务 | `docker compose --profile benchmark up benchmark` |
| test | 单元测试服务 | `docker compose --profile test up test` |
| doctor | 运行前体检 / 失败排障 | `docker compose --profile doctor run --rm doctor` |

## 测试

### 运行全部测试

```bash
# Docker方式
docker-compose --profile test up test

# 本地方式
cd backend
pytest tests/ -v
```

### 测试覆盖率

```bash
cd backend
PYTHONPATH=. pytest tests/ -v --cov=. --cov-report=html
```

### 测试模块说明

| 测试文件 | 覆盖模块 |
|----------|----------|
| test_imaging.py | 光学成像模块（OpticalSystem, PartialCoherentImaging） |
| test_fft.py | 傅里叶变换模块（FFT, 滤波, 相位调制, Numba加速） |
| test_metrics.py | 误差评估模块（MSE, MAE, SSIM, NCC, PSNR） |
| test_optimizer.py | 优化器模块（梯度下降, BFGS, GA, PSO, RL） |
| test_tools.py | 工程化交付层（复现性种子、环境指纹、doctor 体检分类） |
| test_engine.py | 执行引擎（配置驱动批量执行、分目录落盘）与清单比对归因 |
| test_regression.py | **回归验证**：钉死成像/误差/优化收敛的黄金值，守护算法核心行为不变 |

---

## 项目简介

本框架为博士研究生计算光刻与版图优化研究提供Python仿真环境，核心功能包括：

- **光学成像建模**：部分相干成像模型（Hopkins模型）
- **傅里叶变换计算**：FFT/IFFT、频域滤波、相位调制
- **优化算法**：梯度下降、BFGS、遗传算法、粒子群优化
- **误差评估**：MSE、MAE、SSIM、归一化相关系数

## 项目结构

```
.
├── backend/                    # 后端仿真代码
│   ├── core/                   # 核心模块（算法实现，工程化改造不触碰）
│   │   ├── imaging.py          # 光学成像模块
│   │   ├── fft.py              # 傅里叶变换模块
│   │   └── metrics.py          # 误差评估模块
│   ├── algorithms/             # 算法模块（算法实现，工程化改造不触碰）
│   │   ├── optimizer.py        # 基础优化器
│   │   ├── advanced_optimizer.py # 进阶优化器
│   │   └── mask_optimizer.py   # 掩模优化模块
│   ├── tools/                  # 工程化交付层（独立于算法）
│   │   ├── reproducibility.py  # 统一随机种子 + 环境指纹
│   │   ├── doctor.py           # 运行前体检 / 失败分类
│   │   ├── runner.py           # 共享执行引擎：逐 case 校验 + 批量执行 + 分目录落盘 + benchmark 统计
│   │   └── compare.py          # 运行清单比对 / 差异归因（配置/环境/代码）
│   ├── utils/                  # 工具模块
│   │   ├── data_io.py          # 数据处理
│   │   ├── visualization.py    # 可视化
│   │   ├── logger.py           # 日志
│   │   └── config.py           # 配置管理
│   ├── examples/               # 示例代码（原始计算逻辑，保留不变）
│   │   ├── run_optimization.py # 优化示例
│   │   └── performance_benchmark.py # 性能测试
│   ├── tests/                  # 单元测试 + 回归验证
│   ├── config/                 # 配置文件
│   │   ├── default_config.yaml # 默认配置
│   │   └── experiment_example.yaml # 批量实验配置示例（多 case）
│   ├── cli.py                  # 统一命令入口（dev/experiment/benchmark/test/doctor/compare）
│   ├── requirements.txt        # 声明式依赖范围（日常开发）
│   ├── requirements.lock       # 锁定依赖版本（复现实验）
│   └── Dockerfile              # Docker构建文件
├── docker-compose.yml          # Docker Compose配置
├── Makefile                    # 本地/Docker 常用命令收敛
├── .gitignore                  # Git忽略文件
└── README.md                   # 项目说明
```

## 核心功能

### 1. 光学成像模块 (core/imaging.py)

```python
from core.imaging import OpticalSystem, simulate_wafer_image

# 配置光学系统
optics = OpticalSystem(
    wavelength=193.0,  # ArF光源
    na=1.35,           # 高NA浸没式
    sigma=0.75         # 部分相干
)

# 模拟晶圆成像
wafer_image = simulate_wafer_image(mask, optical_system=optics)
```

### 2. 傅里叶变换模块 (core/fft.py)

```python
from core.fft import fft2d, frequency_filter

# 计算频谱
spectrum = fft2d(image, shift=True)

# 低通滤波
filtered = frequency_filter(spectrum, 'lowpass', cutoff=0.3)
```

### 3. 掩模优化 (algorithms/mask_optimizer.py)

```python
from algorithms.mask_optimizer import MaskOptimizer, OptimizationConfig

# 配置优化参数（支持随机种子用于结果复现）
config = OptimizationConfig(
    optimizer_type='gradient_descent',
    max_iter=100,
    learning_rate=0.01,
    random_seed=42  # 设置随机种子确保结果可复现
)

# 执行优化
optimizer = MaskOptimizer(optical_system=optics, config=config)
result = optimizer.optimize(initial_mask, target_image)
```

### 4. 强化学习优化器 (algorithms/advanced_optimizer.py)

```python
from algorithms.advanced_optimizer import ReinforcementLearningOptimizer, SimpleQLearningModel

# 创建RL优化器
rl_optimizer = ReinforcementLearningOptimizer(
    max_iter=100,
    epsilon=0.1,
    seed=42
)

# 可选：接入自定义RL模型
model = SimpleQLearningModel(state_dim=128, action_dim=64)
rl_optimizer.set_model(model)

# 执行优化
result = rl_optimizer.optimize(objective_func, initial_mask, target=target_image)
```

## 框架扩展建议

### GPU加速

```python
# 使用CuPy替代NumPy进行GPU加速
import cupy as cp

# 将数据转移到GPU
mask_gpu = cp.asarray(mask)
spectrum_gpu = cp.fft.fft2(mask_gpu)
```

### 多掩模层优化

```python
# 扩展MaskOptimizer支持多层掩模
class MultiLayerMaskOptimizer(MaskOptimizer):
    def optimize_layers(self, masks: List[np.ndarray], target: np.ndarray):
        # 实现多层联合优化
        pass
```

## 常见问题排查

### 失败快速定位（doctor）

跑挂时先执行 `python -m cli doctor`（或 `make doctor`）。它按四层顺序体检，
并把首个失败**归类打标签**，直接告诉你该查哪儿，同时用退出码区分类别：

| 类别 | 含义 | 退出码 | 排查方向 |
|------|------|--------|----------|
| `[ENV]` | 依赖缺失/版本不符/Python 过旧 | 10 | `pip install -r requirements.lock` 重建环境 |
| `[CONFIG]` | 配置文件缺失/字段非法/校验不过 | 20 | 对照 `config/default_config.yaml` 改配置 |
| `[DATA]` | 输入数据/结果目录不存在或不可写 | 30 | 检查 `--data` / `--output` 路径与权限 |
| `[RUNTIME]` | import 失败/核心链路冒烟异常 | 40 | 检查代码改动，或用 Docker 复现干净环境 |

`experiment` 与 `benchmark` 模式会在正式计算前自动跑一遍 doctor，
体检不过即按上表退出码终止，避免浪费算力也避免产出不可信结果。

### 两台机器结果对不上

两台机器各跑一次 `experiment`（相同 `--seed`）后，**不必手工 diff**，
直接用清单比对命令让工具给结论：

```bash
python -m cli compare 机器A/results/experiment/gd_baseline \
                      机器B/results/experiment/gd_baseline
```

结论会归因并用退出码表达：

- `IDENTICAL`（exit 0）：配置/环境/代码一致，结果应可复现；
- `CONFIG_DIFF`（exit 20）：配置指纹或种子不同 → 先核对参数；
- `ENV_DIFF`（exit 10）：依赖版本/平台/线程数不同 → 用 `requirements.lock` 对齐；
- `CODE_DIFF`（exit 50）：git 版本不同 → 先统一代码。

若结论为 `IDENTICAL` 但数值仍有差异，优先怀疑未固定线程数——已默认锁定为 1。

### FFT边界效应

- **问题**：频谱出现伪影
- **解决**：使用零填充或窗函数
```python
# 零填充
padded = np.pad(image, pad_width=32, mode='constant')
spectrum = fft2d(padded)
```

### 优化算法收敛性

- **问题**：优化不收敛或收敛到局部最优
- **解决**：
  1. 调整学习率（尝试0.001-0.1范围）
  2. 使用学习率调度器
  3. 尝试不同优化器（BFGS通常更稳定）
  4. 使用启发式算法（GA/PSO）跳出局部最优

## 性能优化方向

1. **批量处理**：同时处理多个掩模图案
2. **内存复用**：预分配数组避免重复内存分配
3. **频域近似**：使用TCC分解减少计算量
4. **并行计算**：使用多进程处理独立任务
5. **JIT编译**：使用Numba加速关键计算函数

## 许可证

MIT License
