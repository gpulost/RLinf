# RoboDojo shared World 训练接口

RLinf 分支基于 PR #1930 的 head `7e9e09da76c40f69cf8d121bf4f820b0a07a1f24`。`runtime.patch` 的应用目标为独立 RoboDojo runtime 基线 `6d76a0c4a49a7a47bf5ee3924de2ccd7ecb8a8b7`。应用后的源码对应 [gpulost/RoboDojo 的 78e7450](https://github.com/gpulost/RoboDojo/commit/78e7450e745dc0d5e65a3ea2da31e5185ab9e405)。

在同一个 rollout stage 下运行多个 World 时，把 `rollout.pipeline_stage_num` 设为 1，并将 `env.train.task_config.shared_world` 设为 true。`env.train.task_config.shared_world_lanes_per_world` 指定每个 World 的 lane 数，必须整除每个 rank 的本地环境数。例如 8 卡 128 个训练环境、每个 World 4 个 lane，即每卡 1 个 stage 管理 4 个 World。每个 World 拥有独立的 Isaac 进程，`RoboDojoProcess.world_topology()` 从各进程查询实际 PID 和 lane 数。多个 World 并行推进，返回值按全局 lane 顺序排列。分组和故障清理已通过 CPU 测试，包括 spawn 子进程的并行推进与取消。 若同一 rank 的多个 World 同时 reset，可用 `shared_world_reset_concurrency=1` 把该 rank 的 reset 分批串行执行。环境 step 仍在不同 World 间并行。

RoboDojo 上游的 batch evaluator 支持单进程向量化仿真（single-process vectorized simulation）。一个 Isaac Sim 进程通过 environment cloning 在同一 scene 创建多个环境实例，并按整批重置 episode 状态。PR #1930 的 RLinf 环境 adapter 通过 `RoboDojoProcess` 调用 `robodojo_runtime.bridge.VectorEnv`。runtime 来自 `RLinf/RoboDojo` 的 `rpent` 分支，由 RLinf 与独立项目 RPent（Recursive Physical Agent）共用。基线 runtime 将每个 NativeEnv 的 `num_envs` 固定为 1，为每个 slot 单独启动 Isaac。这里复用上游 scene 的多 env 能力，在训练侧支持同步 step 和单独重置选中的 lane。每个长期 World 在 reset 时可以启动临时 candidate 来准备新初态，因此初始化与 reset 都需要额外的显存空间。[上游 batch evaluator](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/36bfcb7c580b149c6e39ed2eb77d60689152e570/src/eval_client/main.py#L306-L321) · [基线 runtime 启动代码](https://github.com/RLinf/RoboDojo/blob/6d76a0c4a49a7a47bf5ee3924de2ccd7ecb8a8b7/robodojo_runtime/bridge.py#L318-L328)

验证范围为 Put Bottles Into Dustbin、ARX-X5、CPU PhysX。GPU 绑定使用 Linux Landlock、NVIDIA 设备节点和 Vulkan ICD。4 lane 的 cold reset、partial reset、terminal latch、跨 lane 落瓶、两次 partial reset 时其他 lane 的抓持轨迹和全部 10 种瓶型均做了定向验证。8 张 RTX PRO 6000 上，较早的 runtime 快照以 64 env、每卡两个 stage、每 World 4 lane、PPO microbatch 1 完成过一次包含真实 policy 的 rollout 和训练迭代。单 stage 后续专项验证使用驻留模型和零动作，已完整跑过每卡 1 World × 4 lane、1 World × 8 lane、2 World × 4 lane；每卡 4 World × 4 lane 在同卡串行 reset 下也完成了一轮。相机 RGB 对照、长时间训练和任务成功率仍需验证。

单 stage 矩阵默认使用训练配置的随机 reset 和零动作。单独对照 policy 耗时时，设置 `PAIR_ARM=mock`、`real` 或 `graph`，并使用相同的 `PAIR_SEEDS_PATH`。三个对照都给环境返回零动作，只有 `real` 和 `graph` 执行完整 policy。Graph 对照还需要用 `GRAPH_DEXBOTIC_ROOT` 指向支持 sampled CoT 的独立模型 checkout，启用模型层 native Graph 并核对八个 rollout rank 的实际 replay 数。普通随机矩阵不读取这些对照参数，也不做输入哈希。[验证入口](../../examples/embodiment/tools/robodojo_matrix_adapter/driver.py)

在 RoboDojo runtime 基线上检查与应用 patch：

```bash
git -C /path/to/RoboDojo apply --check /path/to/RLinf/contrib/robodojo_shared_world/runtime.patch
git -C /path/to/RoboDojo apply /path/to/RLinf/contrib/robodojo_shared_world/runtime.patch
```

使用 RoboDojo 环境中的 Python 运行 `python -m pytest -q`。环境侧验证不能代替相机、接触、success 和完整 PPO 验证。

**`shared_world_camera_mode: per_camera` 当前已由 public VectorEnv 拒绝。** 固定 pool 与 per-camera 同时启用时，warm reset 后的物体位置会在后续物理 tick 被写回；跨 lane 注入测试因注入位置被覆盖而无法判定过滤是否有效。cold reset 可通过，普通 public API smoke 无法发现此问题。isolated/shared 的 RGB 对照也尚未达到门槛。默认 `tiled` 模式不触发上述已观测的 per-camera 回归。

Candidate camera readiness 超时后至多重建一次。正常回收并成功应用初态后才提交 lane RNG。这一路径通过了 CPU 回归和单 GPU 上的一次重建、连续耗尽重试次数及 cleanup 故障测试。

Random reset 在 candidate 物理稳定性检查失败时只重采失败 lane，各次尝试共享 deadline，camera 超时重建时使用同一输入。固定 seed 模式原样使用调用者给出的 seed。这些分支经过 CPU 回归和受控 GPU 故障注入验证。

### 矩阵启动路径

`examples/embodiment/tools/robodojo_matrix_adapter/run.sh` 接受以下环境变量：

- `MATRIX_RLINF_ROOT` 和 `MATRIX_RUNTIME_ROOT`：必填，分别指向包含 `rlinf/` 和 `robodojo_runtime/` 的源码 checkout。启动时记录 commit 与工作树状态，并在 driver 中检查实际 import 来源。
- `MATRIX_CONFIG_PATH`：实测 workload 的 resolved YAML 路径。调用方需自行提供对应模型、checkpoint、拓扑和采集参数的配置；本仓不包含原任务私有配置和 checkpoint。
- `ROBODOJO_ASSETS_ROOT`：包含 `Assets/` 的目录。显式设置时也会覆盖 YAML 中的 train/eval `assets_path`，因为 worker 优先读取该配置。
- `MATRIX_PYTHON`：已安装 simulator、Ray、RLinf 和模型依赖的 Python 可执行文件。
- `MATRIX_TRITON_OVERLAY`：可选的 Triton overlay 目录；显式设为空字符串可关闭 overlay，使用 Python 环境已有的 Triton。

不设置上述可选变量时保留原有实验机路径和 YAML 中的资产配置。使用其它机器时应显式设置；仅设置源码路径并不能完成环境安装，YAML 内的 checkpoint、seed 等路径也须自行适配。所有模式都需要 `PAIR_BASE_DEXBOTIC_ROOT`、`PAIR_ABLATION_ROOT` 中的真实模型及 ablation 源码；在原实验机以外需显式设置这两个路径。graph 模式还需要匹配的 `GRAPH_DEXBOTIC_ROOT` 和 checkpoint。运行脚本需要已有独占的 8 GPU 和 Isaac Sim 环境，不负责资源申请；此处仅参数化路径，未验证其它镜像或 checkpoint 的 GPU rollout。

例如，在已准备好上述外部依赖和配置的机器上，从 RLinf checkout 根目录启动 2 World × 16 lane：

```bash
export MATRIX_RLINF_ROOT="$PWD"
export MATRIX_RUNTIME_ROOT=/path/to/robodojo-runtime
export MATRIX_CONFIG_PATH=/path/to/resolved-workload.yaml
export ROBODOJO_ASSETS_ROOT=/path/to/robodojo-assets
export MATRIX_PYTHON=/path/to/isaac-environment/bin/python
export MATRIX_TRITON_OVERLAY=''  # 使用 Python 环境中的 Triton
export PAIR_BASE_DEXBOTIC_ROOT=/path/to/dexbotic-source
export PAIR_ABLATION_ROOT=/path/to/ablation-runtime
export MATRIX_OUTPUT=/path/to/new-private-output
export MATRIX_WORLDS=2 MATRIX_LANES=16 MATRIX_TOTAL_ENVS=256
mkdir -p "$MATRIX_OUTPUT"
bash examples/embodiment/tools/robodojo_matrix_adapter/run.sh
```
