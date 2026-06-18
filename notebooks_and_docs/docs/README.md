# fb MPI Pipeline

这份说明对应当前版本的：

- `fb_vs_R_Paralell_MPI_modification.py`
- `run_fb_MPI_modification.sh`
- `submit_fb_grid_zgt0.sh`

## 单次运行参数表

命令格式：

```bash
mpirun -np 2 python <script.py> [R_max] [R_num] [logM_low] [logM_up] [z_target] [z_tol] [logT] [logrho] [resume] [completion_mode] [completion_start_slice] [skip_halo_build]
```

| 参数 | 类型 | 默认值 | 含义 |
|---|---|---:|---|
| `R_max` | `float` | `10.0` | 最大 cut 半径，单位为 `R200`。例如 `10` 表示计算到 `10 R200`。 |
| `R_num` | `int` | `20` | 径向采样点数。当前代码使用 `np.linspace(C_min, R_max, R_num)` 生成 `R_num` 个半径点，其中 `C_min=min(0.05, R_max/R_num)`，不从 0 开始。 |
| `logM_low` | `float` | `10.0` | halo 质量下限，按 `log10(M200/Msun)` 理解。 |
| `logM_up` | `float` | `11.0` | halo 质量上限，按 `log10(M200/Msun)` 理解。 |
| `z_target` | `float` | `0.0` | 目标红移，只处理满足 `abs(z - z_target) <= z_tol` 的 snapshot。 |
| `z_tol` | `float` | `1e-3` | 红移容差。 |
| `logT` | `float` | `4.0` | 温度阈值。主要用于气体分类/兼容旧流程，不影响 `fb(<R)` 主框架。 |
| `logrho` | `float` | `3.5` | 密度阈值。主要用于气体分类/兼容旧流程。 |
| `resume` | `bool` | `False` | 续跑模式。`True` 时在非 `completion_mode` 下按“最后一个已有 slice + 1”继续，不逐 halo 检查旧 slice 完整性。 |
| `completion_mode` | `bool` | `False` | 补全模式。`True` 时逐 slice 检查已有 `halos_kdtree` 文件，只重算缺失或不完整的 halo。 |
| `completion_start_slice` | `int` | `63` | 在 `completion_mode=True` 时，从这个 slice 编号开始补算。 |
| `skip_halo_build` | `bool` | `True` | 是否跳过 `halos_kdtree_*` 构建并直接使用已有文件。首次构建应设为 `False`，后续复用已有 `halos_kdtree` 时设为 `True`。 |

## 批量处理所有红移和质量区间

提交脚本：`submit_fb_grid_zgt0.sh`

`submit_fb_grid_zgt0.sh` 的作用是：

- 自动扫描 Fiducial 输出目录里的所有 snapshot
- 自动找出 `z > 0` 的快照
- 按红移和质量区间批量提交 `run_fb_MPI_modification.sh`
- 质量区间固定为 `9-10`, `10-11`, `11-12`, `12-13`, `13-14`, `14-15`

最简单的用法：

```bash
cd /sqfs/home/z6b340/code
./submit_fb_grid_zgt0.sh
```

当前默认值：

- `R_MAX=20`
- `R_NUM=180`
- `Z_TOL=1e-2`
- `LOG_T=4`
- `LOG_RHO=3.5`
- `RESUME=False`
- `COMPLETION_MODE=False`
- `COMPLETION_START_SLICE=63`
- `SKIP_HALO_BUILD=False`
- `WRITE_PER_HALO_ROWS=0`
- `JOB_PREFIX=fbz`
- `LOG_DIR=/sqfs/home/z6b340/code/logs`

如果你想改参数，在命令前加环境变量即可，例如：

```bash
cd /sqfs/home/z6b340/code
R_MAX=20 R_NUM=60 Z_TOL=1e-2 WRITE_PER_HALO_ROWS=0 ./submit_fb_grid_zgt0.sh
```

常用可调参数：

- `R_MAX`：最大半径
- `R_NUM`：半径采样点数
- `Z_TOL`：红移匹配容差
- `LOG_T`：温度阈值对数
- `LOG_RHO`：密度阈值对数
- `RESUME=True/False`：是否续跑
- `COMPLETION_MODE=True/False`：是否补全模式
- `COMPLETION_START_SLICE`：从哪个 slice 开始补
- `SKIP_HALO_BUILD=True/False`：是否跳过 `halos_kdtree` 构建
- `WRITE_PER_HALO_ROWS=0/1`：是否写每个 halo 的逐行输出
- `BASE_PATH_FIDUCIAL`：如果 fiducial 数据目录变了，可以手动指定
- `JOB_PREFIX`：提交到队列时作业名前缀
- `LOG_DIR`：qsub 的 stdout/stderr 输出目录
- `Z_MIN`：仅提交 `z >= Z_MIN` 的 snapshot
- `Z_MAX`：仅提交 `z <= Z_MAX` 的 snapshot
- `M_LOW_ONLY` 和 `M_UP_ONLY`：只提交某一个质量区间

一个更完整的例子：

```bash
cd /sqfs/home/z6b340/code
R_MAX=20 \
R_NUM=180 \
Z_TOL=1e-2 \
RESUME=False \
COMPLETION_MODE=False \
COMPLETION_START_SLICE=63 \
SKIP_HALO_BUILD=False \
WRITE_PER_HALO_ROWS=0 \
JOB_PREFIX=fbz \
./submit_fb_grid_zgt0.sh
```

提交后你会看到类似输出：

```text
Submitting fbz_s019_m910: z=0.106130, M=[9,10]
  stdout: /sqfs/home/z6b340/code/logs/fbz_s019_m910.out
  stderr: /sqfs/home/z6b340/code/logs/fbz_s019_m910.err
  job id: Request 532999.sqd submitted to queue: SQUID.
```

## 按红移范围筛选

例如只提交 `0.05 <= z <= 0.30`：

```bash
cd /sqfs/home/z6b340/code
Z_MIN=0.05 Z_MAX=0.30 ./submit_fb_grid_zgt0.sh
```

例如只提交 `0.106 <= z <= 10`：

```bash
cd /sqfs/home/z6b340/code
Z_MIN=0.106 Z_MAX=10 ./submit_fb_grid_zgt0.sh
```

## 只跑某一个质量区间

例如只跑 `12-13`：

```bash
cd /sqfs/home/z6b340/code
M_LOW_ONLY=12 M_UP_ONLY=13 ./submit_fb_grid_zgt0.sh
```

同时限制红移范围和质量区间：

```bash
cd /sqfs/home/z6b340/code
Z_MIN=0.05 Z_MAX=0.30 M_LOW_ONLY=12 M_UP_ONLY=13 ./submit_fb_grid_zgt0.sh
```

## 推荐的两阶段提交流程

`halos_kdtree_*` 是按红移复用的，不按质量区间分开存。所以不建议在 `SKIP_HALO_BUILD=False` 时一次性把所有质量区间同时提交。

推荐流程：

1. 先对每个红移只提交一个“种子质量区间”，用于生成 `halos_kdtree_*`

```bash
cd /sqfs/home/z6b340/code
Z_MIN=0.106 Z_MAX=10 M_LOW_ONLY=14 M_UP_ONLY=15 SKIP_HALO_BUILD=False RESUME=False ./submit_fb_grid_zgt0.sh
```

2. 等对应红移的 `halos_kdtree_*` 已生成后，再提交其他质量区间，并复用已有文件

```bash
cd /sqfs/home/z6b340/code
Z_MIN=0.106 Z_MAX=10 M_LOW_ONLY=12 M_UP_ONLY=13 SKIP_HALO_BUILD=True ./submit_fb_grid_zgt0.sh
```

当前脚本也加入了保护：

- 如果 `SKIP_HALO_BUILD=False` 且没有设置 `M_LOW_ONLY/M_UP_ONLY`
- 脚本会拒绝直接提交全部质量区间

## 注意事项

- 这个脚本只会自动筛选 `z > 0`，不会处理 `z = 0`
- `M_LOW_ONLY` 和 `M_UP_ONLY` 必须同时设置，否则脚本会报错退出
- 如果某个高红移 snapshot 只有 `kdtree_group_*`，还没有 `halos_kdtree_*`，首次建议保持 `SKIP_HALO_BUILD=False`
- 如果不想 txt 文件太大，保持 `WRITE_PER_HALO_ROWS=0`
- `resume=True` 更适合“从最后一个已有 slice 往后接着跑”
- 如果要补不完整的历史 slice，优先考虑 `completion_mode=True`
