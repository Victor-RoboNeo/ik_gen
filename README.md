# 全身配置库与轨迹 EEF 补全

先采样全身关节配置，用正运动学保存每组配置对应的全部 EEF；再以已知轨迹检索多组 IK 初值、局部求解，并在整条轨迹的候选图中选择连续关节路径。一个末端位置可以对应多种全身配置，库中保留这些分支，而不是把每个 EEF 固定映射成唯一关节姿态。

两类输入都支持：

- 已有全身关节轨迹：保持输入关节轨迹，计算双腕、胸、腰、底盘等配置中定义的全部 EEF，并核查有效性。
- 只有双腕或部分 EEF 轨迹：从配置库生成候选全身关节轨迹，补齐未指定的 EEF；已知的 EEF 始终作为约束核查，不会用最近邻近似冒充达标结果。

这是离线几何处理代码，不需要 PolicyIK checkpoint，也不会启动 teleop、机器人 SDK 或实机控制。库和输入轨迹都用普通数组保存，不读取 pickle。

## 安装与环境

在包含 `pyproject.toml` 与 `src/supermimic` 的项目根目录运行，优先使用项目已有的 Python 3.13 `.venv`。现有环境已经有 NumPy、SciPy 和 MuJoCo 时，无需重新安装或降级；MuJoCo 4 系列也可使用。

```bash
source .venv/bin/activate
python -c 'import sys, numpy, scipy, mujoco; print(sys.version); print("NumPy", numpy.__version__, "SciPy", scipy.__version__, "MuJoCo", mujoco.__version__)'

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=disable
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -m supermimic.ik_gen --help
```

如果已有环境缺少依赖，可单独建立 Python 3.13 环境。该模块直接通过 `PYTHONPATH=src` 运行，不必重装项目全部训练依赖：

```bash
python3.13 -m venv .venv-ik-gen
source .venv-ik-gen/bin/activate
python -m pip install --upgrade pip
python -m pip install 'numpy>=2.1' 'scipy>=1.15' 'mujoco>=3.1,<5'
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=disable
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
python -m supermimic.ik_gen --help
```

后续命令都在同一项目根目录及同一环境执行。这里只做运动学计算，不需要显示器、EGL 渲染或 GPU；`MUJOCO_GL=disable` 用于避免无用的图形上下文初始化。

## 先跑独立双臂示例

示例 XML 不依赖外部资产，包含共享腰部转轴、两个三关节手臂，以及左腕、右腕、胸部三个 EEF。它用于验证流程，示例 JSON **关闭了碰撞检查**；实际机器人配置应启用检查并校准模型。

```bash
python -m supermimic.ik_gen inspect \
  --config src/supermimic/ik_gen/examples/dual_arm.json

python -m supermimic.ik_gen build \
  --config src/supermimic/ik_gen/examples/dual_arm.json \
  --output outputs/ik_gen/demo_library.npz \
  --samples 2000 --max-attempts 40000 \
  --voxel-size 0.04 --max-per-cell 8 --seed 0

python src/supermimic/ik_gen/examples/make_demo.py \
  --output outputs/ik_gen/demo_input --frames 61 --fps 30
```

先测试已有关节轨迹补全 EEF：

```bash
python -m supermimic.ik_gen complete \
  --config src/supermimic/ik_gen/examples/dual_arm.json \
  --trajectory outputs/ik_gen/demo_input/joints.npz \
  --output outputs/ik_gen/demo_fk_completed.npz
```

再仅用双腕位置轨迹反解全身，补齐胸部 EEF：

```bash
python -m supermimic.ik_gen complete \
  --config src/supermimic/ik_gen/examples/dual_arm.json \
  --library outputs/ik_gen/demo_library.npz \
  --trajectory outputs/ik_gen/demo_input/eef_input.npz \
  --initial-qpos outputs/ik_gen/demo_input/initial_qpos.npy \
  --output outputs/ik_gen/demo_ik_completed.npz \
  --candidates 4 --retrieval-count 12 \
  --position-tolerance 0.003 --max-velocity 2 --edge-substeps 3
```

示例还生成 `left_only.npz`，可以替换 `--trajectory` 来测试“只给左腕，补齐右腕和胸部”。这些示例由 FK 生成 world 绝对位置，EEF 输入应标记 `pose_mode="absolute"`、`coordinate_frame="world"`；腕部四元数为 NaN，表示只约束位置，不约束朝向。已有文件默认拒绝覆盖；确认后可以在对应命令后加 `--force`。

## T1 全身配置库

`examples/t1.json` 使用仓库已有的 `models/astribot_t1/model/mjcf/robot/t1_kinematic.xml`。它启用底盘 x/y/yaw、四个躯干关节和双臂，共 21 个采样坐标，输出 `left_wrist`、`right_wrist`、`chest`、`waist`、`base` 五个 EEF；头部和夹爪保持模型默认姿态。底盘 x/y 的采样范围为 ±1.5 m，yaw 为 ±π，修改 JSON 即可调整任务范围。

```bash
python -m supermimic.ik_gen inspect \
  --config src/supermimic/ik_gen/examples/t1.json

python -m supermimic.ik_gen build \
  --config src/supermimic/ik_gen/examples/t1.json \
  --output outputs/ik_gen/t1_library_200k.npz \
  --samples 200000 --max-attempts 4000000 \
  --voxel-size 0.05 --max-per-cell 8 \
  --min-joint-distance 0.05 --seed 0
```

将目标轨迹整理为下文格式后运行。这里的 `trajectory/t1_wrists.npz` 是需要替换成实际轨迹的输入路径，文件中的腕部名称必须使用 `left_wrist` 和 `right_wrist`：

```bash
python -m supermimic.ik_gen complete \
  --config src/supermimic/ik_gen/examples/t1.json \
  --library outputs/ik_gen/t1_library_200k.npz \
  --trajectory trajectory/t1_wrists.npz \
  --output outputs/ik_gen/t1_completed.npz \
  --candidates 8 --retrieval-count 32 \
  --position-tolerance 0.01 --orientation-tolerance-deg 2 \
  --edge-substeps 3
```

速度和加速度边界由任务及机器人额定值决定。可在配置中填 `velocity_limits`、`acceleration_limits`：数值标量或长度为模型 `nv` 的向量；也可通过 `--max-velocity`、`--max-acceleration` 传入标量，覆盖配置。平移自由度的单位是 m/s、m/s²，旋转自由度为 rad/s、rad/s²。未设置时对应限制为无限，不应将其理解为已经符合实机限速。混合了底盘平移和关节旋转的模型，建议在配置中使用按 `nv` 顺序排列的向量。

## 为其他模型写配置

`model_path` 相对于 JSON 文件所在目录解析，其他名称使用 MuJoCo XML 中真实的关节、body 或 site 名称。`inspect` 会输出关节列表、EEF、采样边界、模型标识和 neutral 位姿的有效性，先检查这些内容再建大库。

最小结构如下，示意名称需要换成模型里的实际名称：

```json
{
  "model_path": "robot.xml",
  "active_joints": ["waist_yaw", "left_shoulder", "right_shoulder"],
  "joint_ranges": {"waist_yaw": [-0.6, 0.6]},
  "neutral_joints": {"waist_yaw": 0.0},
  "locked_joints": {"head_yaw": 0.0},
  "end_effectors": {
    "left_wrist": {"site": "left_tcp"},
    "right_wrist": {"site": "right_tcp"},
    "chest": {"body": "chest_link", "position": [0, 0, 0.1], "quaternion": [1, 0, 0, 0]}
  },
  "collision_check": true,
  "penetration_tolerance": 0.001
}
```

- `active_joints` 指定允许变化的 hinge/slide 关节；未选中的坐标保持 neutral。`locked_joints` 不能同时列入显式 `active_joints`。
- 有模型关节限位时默认使用原始范围，可用 `joint_ranges` 缩小；无限位关节必须提供有限范围。范围和 hinge 的值都用弧度，slide 用米。
- EEF 可引用 site，也可引用 body 加局部位置和局部 `wxyz` 姿态偏移。输出始终是 world 坐标。
- `workspace_bounds` 可按 EEF 名给出 `[[xmin,ymin,zmin],[xmax,ymax,zmax]]`，仅保留该区域内配置。
- 支持单个浮动根关节的有界平面采样：配置 `free_base` 中的 `joint`、`position_lower`、`position_upper`、`yaw_range`；固定的 xyz 分量可令上下界相等。只采样平移和直立根的 yaw，不采样 roll/pitch。`yaw_range` 必须位于 `[-π, π]` 内；跨切口或多圈转动需要先重设参考系或使用模型内显式 chassis yaw 关节。
- `collision_check` 使用 MuJoCo 模型已有的碰撞几何、接触排除和过滤设置，容许的穿透深度由 `penetration_tolerance` 指定；不能检测模型没有描述的障碍。

共享的全身关节向量决定全部 EEF。不会把双腕、胸、腰、底盘的独立位姿随意拼接成一个可能互相矛盾的机器人姿态。

## 输入轨迹格式

统一约定：位置用米，关节角用弧度，姿态为 `[qw, qx, qy, qz]`。`eef_poses` 最后一维依次为 `[x, y, z, qw, qx, qy, qz]`；它表示相对偏移还是绝对位姿由下文标签决定。每条轨迹必须提供严格递增的 `time_s[T]`，或一个正数标量 `fps`，不会猜测控制频率。关节轨迹 `qpos`/`joint_pos` 的含义不变，补全输出始终为 world 绝对位姿。

### 批量处理完整轨迹目录

将每条原始完整轨迹存为一个 NPZ，再把目录传给 `--trajectory`，同时将 `--output` 指向独立的输出目录：

```bash
python -m supermimic.ik_gen complete \
  --config src/supermimic/ik_gen/examples/t1.json \
  --library outputs/ik_gen/t1_library_200k.npz \
  --trajectory trajectory/full_episodes \
  --output outputs/ik_gen/completed_episodes \
  --candidates 8 --retrieval-count 32 \
  --position-tolerance 0.01 --orientation-tolerance-deg 2
```

命令递归读取目录中的 `.npz`，每条输入只调用一次完整 IK 求解，保留全部帧和输入时间轴，不提前切成 2 秒或 61 帧片段，也不自动重采样。每源输出一个 NPZ，并保留相对路径，例如 `full_episodes/train/episode_001.npz` 对应 `completed_episodes/train/episode_001.npz`。

`complete` 当前为每源输出**一条**通过检查的关节路径，`qpos` 形状为 `[T,nq]`；`--candidates` 是每帧搜索候选数量，不是最终输出路径数量。需要保留同一目标的多条完整候选路径时，使用下文 Fusion 的 `omni_ik search --top-k`，其 `qpos` 为 `[P,T,nq]`。

目录输出的 `metadata_json` 包含 `source_id`、`pipeline_source_id`、`source_trajectory` 和 `whole_trajectory=true`。源 ID 沿用输入字段或 metadata 中的源 ID，未提供时使用相对于输入目录、去掉后缀的路径。

输出目录可直接交给 Fusion 的 `train-world-model` 和 `train-policy` 的 `--dataset`，同时提供对应 `--robot-config`。训练加载完整轨迹后，按源轨迹和候选路径分别建立连续窗口；不跨源或跨候选拼接，也不导出合并的 `transitions.npz`。同一批训练轨迹应采用一致的固定采样频率。

### 已有关节轨迹，补齐 EEF

NPZ 包含以下任一种：

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `qpos` | `[T, nq]` | MuJoCo 模型完整 qpos，严格按模型原生顺序 |
| `time_s` 或 `fps` | `[T]` 或标量 | 实际轨迹时间 |

或者使用按名称匹配的关节数组：

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `joint_pos` | `[T, J]` | 模型全部 scalar hinge/slide 关节的位置 |
| `joint_names` | `[J]` 字符串 | 与 `joint_pos` 每列对应的关节名称 |
| `root_pos_w` | `[T, 3]` | 模型有浮动根时需要 |
| `root_quat_w` | `[T, 4]` | 模型有浮动根时需要，wxyz |
| `time_s` 或 `fps` | `[T]` 或标量 | 实际轨迹时间 |

关节输入按原值保留，超出采样范围、锁定规则、碰撞规则或显式速度/加速度边界时会失败，不会静默裁剪。若同时提供 `eef_poses`，还会核查关节轨迹是否满足这些目标。

也可以直接读取本项目的 motion 目录：需要 `joint_pos.npy` 和 `joint_names.json`，可带 `root_pos_w.npy`、`root_quat_w.npy`。时间从 `time_s.npy`、`fps.npy` 或 `metadata.json` 中的 `fps/frame_rate/sample_rate_hz/dt` 读取。存在多个片段的 `motion_ends.npy` 时，必须显式选择片段，避免把两条动作之间的跳变当成连续轨迹：

```bash
python -m supermimic.ik_gen complete \
  --config src/supermimic/ik_gen/examples/t1.json \
  --trajectory path/to/motion_directory --clip 0 \
  --output outputs/ik_gen/t1_clip0_completed.npz
```

`--clip` 从 0 开始，仅用于上述 named-joint motion 目录，不用于单个 NPZ 或 NPZ 批处理目录。

### 只有部分 EEF 轨迹，反解全身

NPZ 必须包含 `eef_names[K]`、`eef_poses[T,K,7]` 和 `time_s[T]` 或 `fps`。可以只提供双腕，或只提供其中一个 EEF，其他部分由选定的全身配置补齐。

未标记位姿模式的 EEF 输入默认是 `pose_mode="relative"`、`coordinate_frame="default_eef"`。default 指 `robot.neutral` 对应的末端 FK 位姿，已经包含模型默认/keyframe、`neutral_joints` 和 `locked_joints` 的设置。每个输入 EEF 按名字找自己的默认位姿，左右腕各有一个参考。锚点不使用实测关节或 `initial_qpos`。

相对输入是逐帧增量。第一帧从默认末端出发，之后右乘到上一帧：`T_0 = FK(robot.neutral) @ delta_0`，`T_t = T_{t-1} @ delta_t`。平移在相乘前的末端局部轴下，`p_t = p_{t-1} + R_{t-1} @ dp_t`，`Q_t = Q_{t-1} * dQ_t`，四元数顺序为 wxyz。某一帧的 xyz 或四元数整块为 NaN 时，该分量保持未约束，也不推进对应的累计状态。零平移和单位四元数 `[1,0,0,0]` 表示相对上一帧不动。

最简相对输入，两只手每帧沿自己的当前局部 x 轴前进 1 mm：

```python
import numpy as np

time_s = np.arange(61) / 30.0
delta = np.zeros((61, 2, 7))
delta[..., 3] = 1.0
delta[..., 0] = 0.001
np.savez_compressed(
  "t1_wrists_relative.npz",
  eef_names=np.asarray(["left_wrist", "right_wrist"]),
  eef_poses=delta,
  time_s=time_s,
  pose_mode="relative",
  coordinate_frame="default_eef",
  quaternion_order="wxyz",
)
```

将前面的 `complete` 命令中 `--trajectory` 改为 `t1_wrists_relative.npz` 即可。已记录的 world 绝对位置应显式标记 `absolute`，例如只约束双腕位置：

```python
import numpy as np

# left_xyz/right_xyz: 实际记录的 world 坐标位置，形状为 [T, 3]。
targets = np.full((len(left_xyz), 2, 7), np.nan)
targets[:, 0, :3] = left_xyz
targets[:, 1, :3] = right_xyz
np.savez_compressed(
  "t1_wrists.npz",
  eef_names=np.asarray(["left_wrist", "right_wrist"]),
  eef_poses=targets,
  fps=np.asarray(60.0),
  pose_mode=np.asarray("absolute"),
  coordinate_frame=np.asarray("world"),
  quaternion_order=np.asarray("wxyz"),
)
```

想约束腕部姿态时，再填入 `targets[..., 3:]` 的 wxyz 四元数。一个 xyz 块必须全部有限或全部 NaN；一个四元数块也必须全部有限或全部 NaN。xyz 有值、四元数全 NaN 表示仅约束位置；整个 EEF 为 NaN 表示该帧不约束它。EEF-only 模式的每帧至少要有一项位置或朝向约束。

旧输入已有 `coordinate_frame="world"` 时，仍按绝对位姿解释；旧 world 数据若没有任何标签，应补上 `pose_mode="absolute"` 和 `coordinate_frame="world"`。共享的 `normalize_eef_trajectory` 按 EEF 名字完成相对转换并保留 NaN 未约束项，搜索、重采样、补全和控制器运行都使用同一入口。规范输出标记为 `pose_mode="absolute"`、`coordinate_frame="world"`，不会在第二次读取时再次叠加默认末端位姿。

可以先查看 world 目标，再运行前面的 `complete`：

```python
from supermimic.ik_gen import RobotModel
from supermimic.ik_gen.trajectory import load_trajectory, normalize_eef_trajectory

robot = RobotModel("src/supermimic/ik_gen/examples/t1.json")
canonical = normalize_eef_trajectory(robot, load_trajectory("t1_wrists_relative.npz"))
print(canonical["pose_mode"], canonical["coordinate_frame"], canonical["eef_poses"][0])
```

Fusion 的多路径搜索可在搜索前自动重采样到 30 Hz，无需额外的 `resample` 子命令；在当前项目根目录执行：

```bash
python -m supermimic.omni_ik search \
  --robot src/supermimic/ik_gen/examples/t1.json \
  --library outputs/ik_gen/t1_library_200k.npz \
  --input t1_wrists_relative.npz --fps 30 \
  --top-k 4 --candidates 8 --retrieval-count 32 \
  --position-tolerance 0.01 --orientation-tolerance-deg 2 \
  --output outputs/ik_gen/t1_searched_paths.npz
```

`--initial-qpos initial.npy` 将形状为 `[nq]` 的向量作为**第一帧硬约束**，必须已经满足第一帧 EEF。它不是一个允许瞬间跳转的初始化偏好；如果真实初始姿态与第一帧目标不同，应先添加有明确时间长度的过渡段。

## 输出与检查

`complete` 每源的结果为一个压缩 NPZ，以下字段描述其单条完整路径：

| 字段 | 形状/内容 |
| --- | --- |
| `qpos` | `[T, nq]`，完整全身关节配置 |
| `joint_names`、`joint_pos` | 全部 scalar hinge/slide 关节的名称及按此顺序排列的 `[T,J]` 位置 |
| `root_pos_w`、`root_quat_w` | 模型有浮动根时输出，分别为 `[T,3]` 的 world 位置与 `[T,4]` 的 wxyz 姿态 |
| `qvel`、`qacc` | `[T, nv]`，通过相邻 qpos 在模型切空间中的差分估计 |
| `time_s` | `[T]` |
| `pose_mode`、`coordinate_frame`、`quaternion_order` | 显式标量字符串 `absolute`、`world`、`wxyz` |
| `position_unit`、`joint_angle_unit` | 显式标量字符串 `m`、`rad` |
| `eef_names`、`eef_poses` | 所有配置 EEF 的名称与 `[T,E,7]` 位姿 |
| `target_eef_names`、`target_eef_poses` | 按完整 EEF 名单展开的目标，未指定项保留 NaN |
| `position_constraint_mask`、`orientation_constraint_mask` | `[T,E]`，区分实际目标与补全结果 |
| `position_error_m`、`orientation_error_rad` | `[T,E]`，无约束部分为 NaN |
| `metadata_json` | 标量 JSON 字符串，含模型标识、阈值、候选数量和检查说明 |
| `selected_candidate_indices` | IK 模式下选出的各帧候选编号 |

`qvel` 使用相邻帧割线速度；`qacc` 使用相邻割线速度差，边界采用相邻内部估计。它们是离散轨迹的估计值，不代表已构造可直接发送给控制器的连续时间样条。

可以直接查看结果：

```bash
python - <<'PY'
import json
import numpy as np

with np.load("outputs/ik_gen/demo_ik_completed.npz", allow_pickle=False) as data:
  print("qpos:", data["qpos"].shape)
  print("EEF:", data["eef_names"].tolist(), data["eef_poses"].shape)
  errors = data["position_error_m"]
  print("最大受约束位置误差:", np.nanmax(errors), "m")
  print(json.loads(data["metadata_json"].item()))
PY
```

建库每批打印尝试数、保留数、拒绝原因、耗时。最终元数据还记录每个 EEF 实际占据的位置体素数、观测 xyz 范围和关节范围。

## 覆盖、连续性与失败的含义

1. Sobol 在配置给定的有限关节范围内采样，先检查配置，再计算全部 EEF。库按**所有 EEF 联合的位置体素**分桶，同一个桶保留最多 `--max-per-cell` 个有差异的全身配置；`--min-joint-distance` 控制同桶关节近重复的过滤。朝向完整保存并用于检索，但覆盖计数针对位置体素。
2. `--samples 200000` 指希望最终保留 20 万组配置。默认最多尝试目标数的 20 倍；预算耗尽但已经有有效样本时，保存部分库并以退出码 **3** 返回，`target_reached=false`。没有有效样本则报错，不写空库。有限随机采样和体素统计不能证明覆盖连续工作空间的所有点，也不能保证为每个目标找到全部 IK 分支。
3. EEF-only 模式联合检索所有已约束 EEF，选取 `--retrieval-count` 个库初值，加上一帧候选和 neutral，再局部 IK 细化。仅保留满足误差阈值且有效的候选。每帧最多保留 `--candidates` 个有差异的解。
4. 在候选图中剔除超速、插值配置无效或插值 EEF 误差超限的连接，然后用动态规划最小化 `Σ ||Δq||² / Δt`。这个目标倾向减少关节跳变；最优性只针对这次有限候选图，不是整个连续空间的全局最优。
5. 每段检查 `--edge-substeps` 个内部采样点；位置目标线性插值，姿态沿最短旋转弧插值。只对两端共同约束的 EEF 分量检查。离散检查不能证明两检查点之间绝对无碰撞，增加采样密度可提高检查分辨率。
6. 加速度限制在选出路径后进行差分核查。若因此失败，只能说明当前选出的路径不满足限制；当前算法没有把前一段速度作为图状态重新寻找加速度可行的其他路径。降低速度目标、加密/延长轨迹或增加候选可再次尝试，不能据此宣称目标无解。

配置与分段核查仅覆盖运动学约束和模型内静态碰撞，**不证明动态平衡、接触力、重力补偿或电机力矩可行**。当前输出也不是可直接驱动真机的安全认证。对于底盘和躯干的大范围运动，应在下游仿真或动力学检查中进一步验证。

`complete` 找不到达标候选、连续连接失败或输入不一致时，打印具体帧/原因并以非零退出，不保存部分轨迹。默认不覆盖现有文件；`--force` 显式覆盖。成功结果先写临时文件，再原子发布。库记录模型指纹，换了模型、EEF 配置或采样范围后不能静默复用不匹配的旧库，应重新建库。

NPZ 目录模式按源报告成功或失败；某源失败不会保存该源的部分路径，其他源继续处理。最终打印批次汇总，只要有失败就以退出码 **2** 返回；成功源的完整结果保留在输出目录中。

模型指纹使用编译后完整 MJB，严格绑定当前 MuJoCo 模型。更换 MuJoCo 版本或移动资产解析路径后，即使名称相同也可能需要重新建库。`inspect` 的 `collision_enabled_geoms` 会显示模型实际启用了多少个碰撞几何；零个几何不代表已经通过自碰撞检查。

## 已验证的 T1 示例

2026-12-03 验证：34 项测试通过；T1 保留 200,000 条配置，共尝试 200,175 次。按 5 cm 位置体素统计，底盘占据 3,600 格、胸部 48,674 格、腰部 13,403 格，左腕 113,231 格、右腕 113,128 格。这些数字描述有限采样的覆盖，不代表所有连续目标均有解。

生成的库：`outputs/ik_gen/t1_library_200k.npz`。61 帧、30 Hz 的合成关节轨迹保存在 `outputs/ik_gen/t1_test_joints.npz`，对应仅双腕约束为 `outputs/ik_gen/t1_test_wrists.npz`。FK 补全保留关节原值；双腕反解最大位置误差 1.145 mm、最大朝向误差 0.096°。结果分别为 `t1_fk_completed.npz` 和 `t1_ik_completed.npz`，统计见 `outputs/ik_gen/verification.json`。这是合成运动学测试，未进行实机测试或动力学平衡认证。

在前述环境中，现有测试输入可直接复现；新输出默认拒绝覆盖：

```bash
python -m supermimic.ik_gen complete \
  --config src/supermimic/ik_gen/examples/t1.json \
  --library outputs/ik_gen/t1_library_200k.npz \
  --trajectory outputs/ik_gen/t1_test_wrists.npz \
  --initial-qpos outputs/ik_gen/t1_initial_qpos.npy \
  --output outputs/ik_gen/t1_completed_replay.npz \
  --candidates 4 --retrieval-count 8 \
  --position-tolerance 0.003 --orientation-tolerance-deg 0.5
```

检查代码：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q src/supermimic/ik_gen/tests
```
