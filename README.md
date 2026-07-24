# 计算光刻与版图优化仿真框架

基于 Python 的掩模图案优化仿真框架，用于计算光刻研究中的算法开发与验证。

## 快速开始

### 1. 环境自检（第一步！）

安装依赖后，先运行环境自检确认一切正常：

```bash
cd backend
pip install -r requirements.txt
python -m cli doctor
```

`doctor` 会逐项检查：
- **运行环境**：Python 版本、Numba JIT、Matplotlib 后端、随机种子复现性
- **依赖包**：每个包的版本是否与 `requirements.txt` 一致
- **模块导入**：所有核心模块能否正常导入
- **配置**：YAML 语法、字段合法性
- **数据/权限**：输出目录是否可写

任何一项失败都会给出明确分类和修复建议。

### 2. 三种运行模式

| 模式 | 用途 | 特点 | 命令 |
|------|------|------|------|
| **dev** | 日常开发调试 | 32x32 小图、20 迭代、快速反馈、DEBUG 日志 | `python -m cli dev` |
| **experiment** | 批量实验跑数 | 64x64、100 迭代、固定随机种子、结构化输出、可复现 | `python -m cli experiment` |
| **benchmark** | 性能基准对比 | 多尺寸、多次重复取均值、输出 JSON 结果 | `python -m cli benchmark` |

也可以使用 Makefile：

```bash
make dev          # 开发模式
make experiment   # 批量实验
make benchmark    # 性能测试
make doctor       # 环境自检
make test         # 单元测试
```

或使用 shell 脚本：

```bash
./scripts/dev.sh
./scripts/experiment.sh
./scripts/benchmark.sh
./scripts/doctor.sh
```

### 3. Docker 运行

```bash
# 构建镜像
make docker-build

# 各模式运行
make docker-dev          # Docker 中开发模式
make docker-experiment   # Docker 中实验模式
make docker-benchmark    # Docker 中性能测试
make docker-doctor       # Docker 中环境自检
make docker-test         # Docker 中单元测试

# 停止
make docker-down
```

### 4. 自定义配置

三种模式各有对应的默认配置文件：

| 文件 | 模式 |
|------|------|
| [config/dev_config.yaml](backend/config/dev_config.yaml) | 开发模式 |
| [config/experiment_config.yaml](backend/config/experiment_config.yaml) | 批量实验 |
| [config/benchmark_config.yaml](backend/config/benchmark_config.yaml) | 性能测试 |
| [config/default_config.yaml](backend/config/default_config.yaml) | 参考默认值 |

自定义配置通过 `--config` 传入，会覆盖默认参数：

```bash
python -m cli experiment --config my_experiment.yaml
python -m cli experiment --seed 123  # 覆盖随机种子
```

## 可复现性保障

- **依赖版本固定**：所有包在 [requirements.txt](backend/requirements.txt) 中使用 `==` 精确锁定
- **随机种子**：dev/experiment 模式固定 `random_seed=42`，同配置两次运行结果完全一致
- **元数据记录**：每次实验自动保存 `*_metadata.json`，记录 Python 版本、NumPy 版本、时间戳、种子、最终指标
- **配置快照**：每次运行保存实际使用的 `resolved_config.yaml`
- **Docker 固定基础镜像**：`python:3.11-slim` + 固定系统依赖

## 故障排查

### 环境问题

运行 `python -m cli doctor`，根据报告中的 `[FAIL]` 项和 `->` 修复提示处理：

- Python 版本不符 → 安装 3.9-3.12 版本
- 包版本不符 → `pip install -r requirements.txt`（强制重装）
- Numba JIT 失败 → 检查 numpy 与 numba 版本兼容性

### 配置问题

```bash
python -m cli doctor --config your_config.yaml
```

会验证 YAML 语法和 optical_system / optimization 字段合法性。

### 数据/权限问题

- 输出目录不可写 → 检查 `results/` 目录权限
- 输入数据缺失 → 确认 `--data-dir` 路径正确

### 结果不可复现

1. 确认使用 `experiment` 模式（固定种子）
2. 检查 `*_metadata.json` 中的 seed 字段
3. 对比两次运行的 `resolved_config.yaml`
4. 确认 `requirements.txt` 版本一致

## 测试

```bash
# 本地
make test

# Docker
make docker-test

# 覆盖率
cd backend && PYTHONPATH=. pytest tests/ -v --cov=. --cov-report=term-missing
```

| 测试文件 | 覆盖模块 |
|----------|----------|
| test_imaging.py | 光学成像模块（OpticalSystem, PartialCoherentImaging） |
| test_fft.py | 傅里叶变换模块（FFT, 滤波, 相位调制, Numba加速） |
| test_metrics.py | 误差评估模块（MSE, MAE, SSIM, NCC, PSNR） |
| test_optimizer.py | 优化器模块（梯度下降, BFGS, GA, PSO, RL） |

---

## 项目简介

本框架为博士研究生计算光刻与版图优化研究提供 Python 仿真环境，核心功能包括：

- **光学成像建模**：部分相干成像模型（Hopkins模型）
- **傅里叶变换计算**：FFT/IFFT、频域滤波、相位调制
- **优化算法**：梯度下降、BFGS、遗传算法、粒子群优化
- **误差评估**：MSE、MAE、SSIM、归一化相关系数

## 项目结构

```
.
├── backend/                        # 后端仿真代码
│   ├── cli.py                      # 统一命令行入口
│   ├── core/                       # 核心算法（不要随意修改）
│   │   ├── imaging.py              # 光学成像模块
│   │   ├── fft.py                  # 傅里叶变换模块
│   │   └── metrics.py              # 误差评估模块
│   ├── algorithms/                 # 优化算法（不要随意修改）
│   │   ├── optimizer.py            # 基础优化器
│   │   ├── advanced_optimizer.py   # 进阶优化器
│   │   └── mask_optimizer.py       # 掩模优化模块
│   ├── utils/                      # 工程化工具
│   │   ├── runner.py               # 实验运行器
│   │   ├── doctor.py               # 环境自检
│   │   ├── config.py               # 配置管理
│   │   ├── data_io.py              # 数据处理
│   │   ├── visualization.py        # 可视化
│   │   └── logger.py               # 日志
│   ├── examples/                   # 示例代码
│   │   ├── run_optimization.py     # 独立优化示例
│   │   └── performance_benchmark.py # 独立性能测试
│   ├── config/                     # 模式配置文件
│   │   ├── default_config.yaml
│   │   ├── dev_config.yaml
│   │   ├── experiment_config.yaml
│   │   └── benchmark_config.yaml
│   ├── tests/                      # 单元测试
│   ├── requirements.txt            # 固定版本依赖
│   └── Dockerfile                  # Docker 构建
├── scripts/                        # Shell 便捷脚本
│   ├── dev.sh
│   ├── experiment.sh
│   ├── benchmark.sh
│   └── doctor.sh
├── docker-compose.yml              # Docker Compose（多 profile）
├── Makefile                        # 统一命令入口
└── README.md
```

## 核心功能

### 1. 光学成像模块 (core/imaging.py)

```python
from core.imaging import OpticalSystem, simulate_wafer_image

optics = OpticalSystem(wavelength=193.0, na=1.35, sigma=0.75)
wafer_image = simulate_wafer_image(mask, optical_system=optics)
```

### 2. 傅里叶变换模块 (core/fft.py)

```python
from core.fft import fft2d, frequency_filter

spectrum = fft2d(image, shift=True)
filtered = frequency_filter(spectrum, 'lowpass', cutoff=0.3)
```

### 3. 掩模优化 (algorithms/mask_optimizer.py)

```python
from algorithms.mask_optimizer import MaskOptimizer, OptimizationConfig

config = OptimizationConfig(
    optimizer_type='gradient_descent',
    max_iter=100,
    learning_rate=0.01,
    random_seed=42
)
optimizer = MaskOptimizer(optical_system=optics, config=config)
result = optimizer.optimize(initial_mask, target_image)
```

## 许可证

MIT License
