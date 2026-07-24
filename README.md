# 计算光刻与版图优化仿真框架

基于 Python 的掩模图案优化仿真框架，用于计算光刻研究中的算法开发与实验复现。

## 快速开始

### 1. 安装依赖

```bash
cd backend

# 创建虚拟环境（推荐）
python3.11 -m venv .venv && source .venv/bin/activate   # macOS/Linux

# 安装依赖
pip install -r requirements.txt          # 兼容版本范围
pip install -r requirements-lock.txt     # 精确锁定版本（跨机器复现用）
```

> **Python 版本要求**: 3.9 ~ 3.12（推荐 3.11）。Docker 使用 Python 3.11。

### 2. 运行（三种方式任选）

#### 方式 A：统一 CLI（推荐）

```bash
cd backend

# 开发模式 - 32x32、20次迭代、DEBUG日志、秒级完成
python cli.py run --mode dev

# 实验模式 - 64x64、100次迭代、固定种子(42)、保存环境快照和全部结果
python cli.py run --mode experiment

# 基准测试 - 多尺寸性能测试
python cli.py benchmark

# 环境诊断 - 检查环境/配置/数据是否就绪
python cli.py check

# 单元测试
python cli.py test --verbose
```

#### 方式 B：Makefile（更简洁）

```bash
make dev           # 开发模式快速验证
make experiment    # 正式实验
make benchmark     # 性能基准测试
make test          # 单元测试
make test-cov      # 测试+覆盖率
make check         # 环境诊断
make info          # 显示系统信息
make install-lock  # 安装锁定版本依赖
```

#### 方式 C：Docker（环境隔离、跨机器一致）

```bash
# 实验模式（默认）
docker compose up --build experiment

# 开发模式（挂载本地代码，热调试）
docker compose --profile dev up --build dev

# 基准测试
docker compose --profile benchmark up --build benchmark

# 单元测试
docker compose --profile test up --build test

# 环境诊断
docker compose run --rm check

# 诊断指定配置（参数透传给 CLI）
docker compose run --rm check check --config /app/config/my_config.yaml

# 透传任意 CLI 参数
docker compose run --rm experiment run --mode dev --seed 99

# 交互式 Shell
docker compose --profile shell run --rm shell
```

> Docker entrypoint 与本地 CLI 使用完全相同的参数。在 `docker compose run` 中，第一个参数可以是 `dev`/`experiment`/`benchmark`/`test`/`check`/`shell` 快捷方式，也可以直接写 CLI 子命令（如 `run`/`check`/`info`）来透传完整参数。

## 三种运行模式

| 模式 | 用途 | 图像尺寸 | 迭代次数 | 随机种子 | 日志级别 | 保存图像 | 环境快照 |
|------|------|----------|----------|----------|----------|----------|----------|
| `dev` | 日常开发调试 | 32×32 | 20 | 不固定 | DEBUG | 否 | 否 |
| `experiment` | 批量实验复现 | 64×64 | 100 | 42 | INFO | 是 | 是 |
| `benchmark` | 性能基准测试 | 多尺寸 | 10 | 42 | WARNING | 否 | 是 |

- **dev 模式**：快速验证逻辑正确性，不追求结果稳定，检查失败仅警告不中断。
- **experiment 模式**：严格模式，环境/配置检查失败立即终止；保存 `environment_snapshot.json`（含所有包版本、平台信息、配置哈希、实验ID）；固定随机种子保证结果可复现。
- **benchmark 模式**：对 FFT、成像模型、误差指标、优化迭代分别做预热+多次计时，输出性能报告。

## 命令参考

### CLI 完整用法

```
python cli.py <子命令> [选项]

子命令:
  run         运行掩模优化
  benchmark   性能基准测试
  test        单元测试
  check       环境与配置诊断
  info        系统信息

run 选项:
  --mode {dev,experiment,benchmark}   运行模式 (默认: experiment)
  --config PATH                       自定义配置文件
  --seed N                            覆盖随机种子
  --threads N                         限制计算线程数
  --no-check                          跳过环境检查

benchmark 选项:
  --config PATH    配置文件
  --sizes 64,128   测试尺寸（逗号分隔）
  --runs N         计时次数
  --warmup N       预热次数

check 选项:
  --config PATH    要诊断的配置文件
  --data PATH      要检查的数据文件（可多次指定）
  --mode MODE      运行模式（影响种子检查逻辑）
```

### 自定义配置

```bash
# 使用自定义配置文件运行实验
python cli.py run --mode experiment --config my_config.yaml --seed 123
```

配置文件格式参见 [config/default_config.yaml](backend/config/default_config.yaml)。模式预设配置会自动加载，用户配置通过 `--config` 合并覆盖。

## 错误分类诊断

框架在运行前自动执行12+项检查，失败时按三类明确报告：

| 错误类别 | 含义 | 典型场景 |
|----------|------|----------|
| `[ERROR][ENVIRONMENT]` | 环境问题 | Python版本不兼容、缺依赖包、Numba JIT不可用、OpenCV库缺失 |
| `[ERROR][CONFIG]` | 配置问题 | 配置文件不存在、YAML语法错误、参数取值非法、输出目录不可写 |
| `[ERROR][DATA]` | 数据问题 | 输入文件缺失、文件为空、格式不支持、维度不匹配 |

每个错误附带具体修复建议。experiment 模式下任何检查失败立即退出（exit code 1），不浪费算力。

```bash
# 单独运行诊断
python cli.py check --config my_config.yaml

# 诊断时同时检查数据文件
python cli.py check --data input/mask.npy --data input/target.png
```

## 可复现性保障

1. **固定依赖版本**：`requirements-lock.txt` 锁定所有包版本（含传递依赖）
2. **全局随机种子**：同时设置 `random.seed()`、`np.random.seed()`、`PYTHONHASHSEED`
3. **环境快照**：experiment 模式自动保存 `environment_snapshot.json`，包含：
   - Python 版本、平台架构、CPU 核心数
   - 所有依赖包版本
   - 完整配置内容及 SHA256 哈希
   - 实验唯一ID（时间戳+配置哈希+种子）
4. **线程控制**：通过 `--threads N` 限制 OpenMP/MKL/Numba 线程数，消除并行非确定性

实验结果目录结构：
```
results/experiment/
├── config_exp_<id>.yaml                    # 使用的配置（含实验ID）
├── environment_snapshot_exp_<id>.json      # 环境快照（按实验ID独立保存，不覆盖）
├── run_experiment.log                      # 运行日志
├── opt_exp_<id>_<timestamp>.json           # 标量结果（MSE/SSIM等）
├── opt_exp_<id>_optimized_mask_<ts>.npy    # 优化后掩模数组
├── opt_exp_<id>_history_<ts>.csv           # 收敛历史
├── summary_exp_<id>.png                    # 优化汇总图
└── convergence_exp_<id>.png                # 收敛曲线
```

## 项目结构

```
.
├── backend/
│   ├── cli.py                        # 统一CLI入口（核心命令）
│   ├── core/                         # 核心算法（勿改动行为）
│   │   ├── imaging.py                # 光学成像模型（Hopkins模型）
│   │   ├── fft.py                    # FFT/IFFT、频域滤波
│   │   └── metrics.py                # MSE/MAE/SSIM/NCC/PSNR
│   ├── algorithms/                   # 优化算法
│   │   ├── optimizer.py              # GD/Newton/BFGS
│   │   ├── advanced_optimizer.py     # GA/PSO/RL
│   │   └── mask_optimizer.py         # 掩模优化流程
│   ├── utils/
│   │   ├── env_check.py              # 环境/配置/数据诊断
│   │   ├── errors.py                 # 三类分类异常
│   │   ├── reproducibility.py        # 种子/快照/实验ID
│   │   ├── config.py                 # 配置加载/验证/保存
│   │   ├── logger.py                 # 日志
│   │   ├── data_io.py                # 数据IO
│   │   └── visualization.py          # 可视化
│   ├── config/
│   │   ├── default_config.yaml       # 默认参数
│   │   ├── dev_config.yaml           # 开发模式预设
│   │   ├── experiment_config.yaml    # 实验模式预设
│   │   └── benchmark_config.yaml     # 基准测试预设
│   ├── tests/                        # 单元测试（84个）
│   ├── examples/                     # 示例脚本（旧入口，保留兼容）
│   ├── Dockerfile
│   ├── docker-entrypoint.sh
│   ├── requirements.txt              # 兼容版本范围
│   └── requirements-lock.txt         # 精确版本锁定
├── docker-compose.yml
├── Makefile
└── README.md
```

## 测试

```bash
# CLI 方式
python cli.py test --verbose

# Makefile 方式
make test

# Docker 方式
docker compose --profile test up --build test
```

现有 84 个单元测试覆盖 FFT、成像模型、误差指标、各类优化器，核心算法未做任何行为修改。

## 常见问题

**Q: 两台机器跑出来结果不一样？**
检查环境快照：对比两次实验的 `environment_snapshot.json` 中包版本是否一致；确认随机种子相同（`random_seed: 42`）；使用 `requirements-lock.txt` 安装相同版本。

**Q: Numba JIT 编译失败/慢？**
运行 `python cli.py check` 查看 Numba 状态。numba 0.58+ 支持 Python 3.9-3.12，不支持 3.13+。如无需加速可继续运行（自动回退纯Python）。

**Q: Docker 里中文画图乱码？**
Docker 使用无中文字体的精简镜像，图像标签显示为方块属正常现象，不影响数值结果。如需中文可自行安装字体。
