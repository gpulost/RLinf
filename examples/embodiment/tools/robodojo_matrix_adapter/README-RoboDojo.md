# RoboDojo General pickup rollout 使用说明

R01–R07 的完整性能表、项目改动和历史版本复现步骤见 [8 卡 rollout 性能与复现](20261203-robodojo-rollout-report.md)。

本文覆盖 R06 与 R07 的项目依赖、初始化模式及单机 8 卡 General pickup rollout。实测使用 checkpoint-80000、eager B4，每 GPU 两个 World、每个 World 八条 lane。每条 lane 采集 48 次 decision，每次最多执行 50 个 action，episode 上限为 200 个实际控制步。

## 项目与运行数据

| 项目或数据 | 作用 | 版本与位置 |
| --- | --- | --- |
| RLinf | 环境与 policy adapter、R06 的 RLinf EnvWorker 入口、R07 独立 World driver | [gpulost/RLinf 的 R07 分支](https://github.com/gpulost/RLinf/tree/codex/r07-independent-worlds-20261203)。R07 实测 commit [e017bc1c](https://github.com/gpulost/RLinf/commit/e017bc1c84fc10117c1905f0f3d3a221be635bbd)。本文所在 checkout 包含之后的初始化参数改动。 |
| RoboDojo runtime | Isaac Sim World、共享 lane、reset_dr_fast 和相机读取 | [gpulost/RoboDojo 的 R06 分支](https://github.com/gpulost/RoboDojo/tree/codex/r06-fast-reset-zero-delay-20261203)。R07 实测 [1a4e5391](https://github.com/gpulost/RoboDojo/commit/1a4e5391a7abe978959d5a3ac5a07c65bb1cb42b)，支持 FXAA 和关闭超时修复的版本为 [4ea68cf0](https://github.com/gpulost/RoboDojo/commit/4ea68cf04119c6e057d004aea6c2dfa87adeaa77)。runtime 使用 Isaac Sim 5.1 和配套 IsaacLab。 |
| dexbotic-open 模型代码 | DM05 policy 实现和 checkpoint 加载 | [内部 GitLab 分支 codex/robodojo-80000-ae-inference-20261202](https://gitlab.dexmal.com/robotics/dexbotic-open/-/tree/codex/robodojo-80000-ae-inference-20261202)，实测 commit 8ba3940a4216bd124104bfd5ad34daf9db12fc27。源任务配置见 [SFT 配置](https://gitlab.dexmal.com/robotics/dexbotic-open/-/blob/zrt/dm_sft_20260929/playground/dm05/sft/dm05_1009_sft_robodojo_sim_amp_multi_flow_collection_19tasks_20261111.py)。 |
| dexmalharness | 外部 policy wrapper 和 rollout 诊断脚本 | [gpulost/dexmalharness 分支](https://github.com/gpulost/dexmalharness/tree/codex/general-pickup-controller-20261202)，[policy80000.py](https://github.com/gpulost/dexmalharness/blob/313a0cdcd9d2781335fd016251ef445d93072099/projects/robodojo-policy-diagnostics/checkpoint-80000/policy80000.py) 的 SHA256 与实测运行副本一致。runner 启动时校验 wrapper SHA256。 |
| checkpoint-80000 | SFT 模型权重、processor 和 normalization 文件 | BOS 源为 bos:/dexmal-aa-zrt-data/share/to_wq/dm/user_checkpoints/dm05_sft/dm05-1009-robodojo-sim-collection-19tasks-20261111-20261112/checkpoint-80000，访问需要相应权限。 |
| RoboDojo assets | 机器人、物体、55 个 General pickup layout | 使用带 discovery.json 和 download-verification.json 的完整资产根目录。 |
| checkpoint-1250 | R01 历史 Bottles 实验模型 | R01 使用另一套 policy 路径；本目录的 sft80000 与 R07 示例面向 checkpoint-80000。历史挂载副本为 /liuke/operations/robodojo-shared-world-20261201/checkpoint-1250。 |

权重、资产、运行日志及访问凭据由运行环境提供。历史 R01 的 action 顺序与夹爪单位存在问题，其任务结果不能用于评价模型能力。

## 历史运行目录与挂载

R07 使用的 bd 本地 /liuke 共享目录在 AIHC Job 中映射为 /dexmal-jingxinghui-data。以下是实测路径，迁移到其他节点时需配置相应挂载，并确认目标 Python 环境和文件可访问。

| 内容 | bd 路径 | AIHC Job 内对应路径 |
| --- | --- | --- |
| RLinf checkout | /liuke/operations/robodojo-r07-20261203/rlinf | /dexmal-jingxinghui-data/operations/robodojo-r07-20261203/rlinf |
| RoboDojo runtime checkout | /liuke/operations/robodojo-r07-20261203/runtime | /dexmal-jingxinghui-data/operations/robodojo-r07-20261203/runtime |
| RoboDojo runtime FXAA 版本 | /liuke/operations/robodojo-r06-20261203/aa-fix-runtime | /dexmal-jingxinghui-data/operations/robodojo-r06-20261203/aa-fix-runtime |
| dexbotic-open | /liuke/operations/robodojo-ckpt80000-rollout-20261202/source-model | /dexmal-jingxinghui-data/operations/robodojo-ckpt80000-rollout-20261202/source-model |
| dexmalharness checkout | /liuke/operations/robodojo-general-pickup-harness-20261202 | /dexmal-jingxinghui-data/operations/robodojo-general-pickup-harness-20261202 |
| wrapper | /liuke/operations/robodojo-ckpt80000-eval-20261202/policy80000.py | /dexmal-jingxinghui-data/operations/robodojo-ckpt80000-eval-20261202/policy80000.py |
| checkpoint-80000 | /liuke/operations/robodojo-ckpt80000-eval-20261202/checkpoint-80000 | /dexmal-jingxinghui-data/operations/robodojo-ckpt80000-eval-20261202/checkpoint-80000 |
| 完整资产 | /liuke/operations/robodojo-general-pickup-full-assets-20261202 | /dexmal-jingxinghui-data/operations/robodojo-general-pickup-full-assets-20261202 |

R07 实测使用 Job 内 /tmp/robodojo-rlinf-recovery-20261202/bin/python、/tmp/robodojo-triton-recovery-20261202/overlay 和 Isaac Sim 5.1 镜像。/tmp 内容属于 Job 临时环境，新 Job 需准备等价环境。需要 GPU graphics 和 compute 能力，以及可访问上述共享文件的 GPU Job。

## 两种初始化方式

独立 World driver 的 r07_coordinator.py 接收 --world-init-mode。

| 参数值 | 启动方式 |
| --- | --- |
| parallel_rank | 八个 rank 一起开始；每张 GPU 的第一个 World 完成初始 reset 和首帧后，同卡第二个 World 开始。 |
| staggered_world | 默认模式。按 world_id = rank + 8 × world_index 每隔 7.5 秒发起 World，16 个请求计划在 112.5 秒内发出。 |

两种模式下，World 拿到首帧且同 GPU policy 就绪后即可独立采集。同卡两个 World 共用一份 policy 和一个请求队列，每个请求的八条 lane 以 B4 microbatch 推理。parallel_rank 采用 R06 风格的 rank 并行和同卡依次准备，其精确执行顺序不同于历史 R06。此 coordinator 的 rollout 采用 R07 独立 World driver。R06 原运行通过 RLinf EnvWorker 在同卡两个 World 的 batch 末汇合。参数仅选择独立 World driver 的初始化方式。

## 配置与启动

以下示例在具备上述历史挂载和已准备好 Python 环境的 AIHC Job 内运行。将路径替换为当前环境实际位置，并检查配置文件中 assets_path、task_config.save_dir、model_path 等路径。OUTPUT_DIR 必须是尚不存在的目录。

使用 R07 实测配置时，可先复制 /dexmal-jingxinghui-data/operations/robodojo-r07-20261203/config.yaml 到自己的工作目录。要使用经过专项检查的 FXAA 设置，需要 runtime 4ea68cf0 或其后兼容版本，并在 env.train.task_config 中设置：

    shared_world_reset_mode: reset_dr_fast
    shared_world_capture_mode: zero_delay
    shared_world_capture_extra_reads: 0
    shared_world_warm_reset_extra_captures: 0
    shared_world_zero_delay_aa_mode: FXAA
    shared_world_reset_concurrency: 1

reset_dr_fast 按 lane 随机选择 layout 和 simulator seed，并在当前 World 直接替换初始状态；首次抽到的不稳定场景也进入 episode。zero-delay 在本次渲染结束后每视图读取一次。DLAA 与 FXAA 会改变 policy RGB 输入，使用时记录实际 AA 模式。R07 历史整轮使用 DLAA；R06 的 FXAA 图像边界专项检查为 15/15 通过。

    export MATRIX_RLINF_ROOT=/dexmal-jingxinghui-data/operations/robodojo-r07-20261203/rlinf
    export MATRIX_RUNTIME_ROOT=/dexmal-jingxinghui-data/operations/robodojo-r06-20261203/aa-fix-runtime
    export SFT80000_MODEL_SOURCE=/dexmal-jingxinghui-data/operations/robodojo-ckpt80000-rollout-20261202/source-model
    export SFT80000_MODEL_SHA=8ba3940a4216bd124104bfd5ad34daf9db12fc27
    export SFT80000_WRAPPER=/dexmal-jingxinghui-data/operations/robodojo-general-pickup-harness-20261202/projects/robodojo-policy-diagnostics/checkpoint-80000/policy80000.py
    export SFT80000_WRAPPER_SHA256=effba125b75ea8a7cf4c101d575ddebabc4baabb36adce7bebd88194d5425900
    export SFT80000_CHECKPOINT=/dexmal-jingxinghui-data/operations/robodojo-ckpt80000-eval-20261202/checkpoint-80000
    export ROBODOJO_ASSETS_ROOT=/dexmal-jingxinghui-data/operations/robodojo-general-pickup-full-assets-20261202
    export SFT80000_POLICY_SEED=32751 SFT80000_BATCH_SIZE=4 SFT80000_VELOCITY_GRAPH=0
    export OMNI_KIT_ACCEPT_EULA=YES NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
    export HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false
    export PYTHONPATH=/tmp/robodojo-triton-recovery-20261202/overlay:$MATRIX_RLINF_ROOT:$MATRIX_RUNTIME_ROOT

    CONFIG=/dexmal-jingxinghui-data/operations/robodojo-r07-20261203/config.yaml
    OUTPUT_DIR=/dexmal-jingxinghui-data/operations/my-robodojo-run/run
    /tmp/robodojo-rlinf-recovery-20261202/bin/python \
      "$MATRIX_RLINF_ROOT/examples/embodiment/tools/robodojo_matrix_adapter/r07_coordinator.py" \
      --config "$CONFIG" --output "$OUTPUT_DIR" \
      --world-init-mode staggered_world

将最后一项改为 --world-init-mode parallel_rank 即使用 rank 并行初始化。coordinator 在启动各 rank 后设定共同的未来启动时间，各 rank 分别加载 policy；该命令使用当前可见的八张 GPU，不负责申请 AIHC Job。

R06 的原始 RLinf EnvWorker 入口为 sft80000_run.sh。它通过 SFT80000_PARALLEL_INIT=1 启用八个 rank 并行初始化，SFT80000_LANES_PER_WORLD=8 和 SFT80000_RESET_CONCURRENCY=1 控制实测拓扑与同卡 reset 并发。历史完整启动参数可查看 /liuke/operations/robodojo-r06-20261203/run-parallel.sh；该脚本引用当时的 checkout、运行目录和校验值，应按新环境配置并使用新输出目录。更多 R06 参数见 [GENERAL_PICKUP.md](GENERAL_PICKUP.md) 和 [SFT80000.md](SFT80000.md)。

## 输出与统计

R07 coordinator 输出包括：

- schedule.json 记录初始化模式及计划时间，process-status.json 记录各 rank 状态，complete.json 记录各 rank 退出码。
- rank-*/world-*.jsonl 按 World 记录实际 launch、ready、每次 decision 的执行步数、终止信息、layout、simulator seed 和 action hash。
- rank-*/policy-*.jsonl 记录 policy ready 和 action hash，rank-*/driver.log 记录各进程日志。
- 16 个 World 各 48 个 batch 对应 6,144 个 lane decision。有效控制步根据 executed_steps 汇总，提前成功或截断时少于 307,200 个 action slots。

R07 实测输出、启动/ready 计时及 action 核验见 /liuke/operations/robodojo-r07-20261203/attempt-2/summary.json。R06 FXAA 实测报告在 /liuke/operations/robodojo-r06-20261203/RESULTS-FXAA.md。每个 World 共享同卡 GPU 资源，独立推进仍可能等待同卡 policy 队列与 GPU 执行。当前 R07 driver 直接调用 RoboDojo VectorEnv 并使用 RLinf policy adapter，和完整 RLinf EnvWorker 的逐轨迹等价尚未验证。

General pickup 成功条件是目标相对初始高度上升超过 10 cm。允许不稳定初态时，物体碰撞弹起也可能触发这一条件，应按此设置解释成功率。
