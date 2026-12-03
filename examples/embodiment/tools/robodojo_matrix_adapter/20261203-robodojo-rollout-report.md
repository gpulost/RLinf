# RoboDojo 8 卡 rollout 性能与复现

本文记录 2026-12-01 至 2026-12-03 的 R01–R07 单机 8 卡 rollout，解释实测版本、项目改动、复现步骤和结果核验。R06、R07 使用 General pickup 和 checkpoint-80000；R06 以 RLinf EnvWorker 驱动，R07 使用独立 World driver。每个配置各运行一轮。

## 一、真实 policy 的完整 8 卡 rollout

所有行使用单机 8 张 RTX PRO 6000，每卡一个常驻 policy stage。World × lane 为**每卡**配置。每条 lane 采集 48 次 decision，每次最多执行 50 个 action。episode 可以在 chunk 内提前结束，所以实际执行的控制步数可能少于 action slots。所有行只采集 rollout。

| 编号 | 任务 / checkpoint | 每卡 World × lane | 推理、reset 与相机 | 初始化 | Rollout | Rollout 秒 | 有效 env-step | 单机 lane-chunk/s | 整机 env-step/s | 单卡平均 env-step/s | 单 env 平均 env-step/s | 单 env 平均 s/step | GPU 显存峰值 | 成功 / 已结束 episode |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R01 | Bottles / 1250 | 2 × 16 | sampled CoT + CUDA Graph，旧 action 处理 | 6 分 47 秒 | 43 分 34 秒 | 2,614.303 | 614,400 | 4.70 | 235.01 | 29.38 | 0.92 | 1.089 | 85,610 MiB | 不可评价 |
| R02 | Bottles / 80000 | 2 × 16 | eager B4，原 reset | 8 分 15 秒 | 41 分 55 秒 | 2,514.723 | 614,400 | 4.89 | 244.32 | 30.54 | 0.95 | 1.048 | 84,335 MiB | 0 / 768 |
| R03 | Bottles / 80000 | 2 × 8 | eager B4，原 reset | 6 分 54 秒 | 26 分 55 秒 | 1,614.656 | 307,200 | 3.81 | 190.26 | 23.78 | 1.49 | 0.673 | 73,336 MiB | 0 / 384 |
| R04 | General pickup / 80000 | 2 × 8 | eager B4，原 reset，单次取帧 | 59 分 53 秒 | 90 分 38 秒 | 5,438.047 | 300,500 | 1.13 | 55.26 | 6.91 | 0.43 | 2.316 | 91,339 MiB | 260 / 1,537（16.92%） |
| R05 | General pickup / 80000 | 2 × 8 | eager B4，原 reset，camera8 | 54 分 52 秒 | 106 分 42 秒 | 6,401.995 | 286,868 | 0.96 | 44.81 | 5.60 | 0.35 | 2.857 | 83,961 MiB | 951 / 1,852（51.35%） |
| R06-DLAA | General pickup / 80000 | 2 × 8 | eager B4，reset_dr_fast，zero-delay 单帧，DLAA | 5 分 57 秒 | 17 分 17 秒 | 1,036.915 | 276,871 | 5.93 | 267.01 | 33.38 | 2.09 | 0.479 | 74,856 MiB | 957 / 1,745（54.84%） |
| R06-FXAA | General pickup / 80000 | 2 × 8 | eager B4，reset_dr_fast，zero-delay 单帧，FXAA | 8 分 03 秒 | 17 分 19 秒 | 1,038.870 | 288,660 | 5.91 | 277.86 | 34.73 | 2.17 | 0.461 | 74,360 MiB | 620 / 1,699（36.49%） |
| R07-DLAA | General pickup / 80000 | 2 × 8 | eager B4，reset_dr_fast，zero-delay 单帧，World 独立推进 | 16 个 World 发起间隔共 112.5 秒 | 16 分 52 秒* | 1,012.331 | 276,875 | 6.07* | 273.50* | 34.19 | 2.14 | 0.468 | 73,817 MiB | 959 / 1,738（55.18%） |

R01/R02 每卡 32 条 lane，共有 12,288 个 lane-chunk。其他行每卡 16 条 lane，共有 6,144 个 lane-chunk。lane-chunk/s 等于 lane decision 数除以 rollout 时间；env-step/s 等于实际执行控制步除以 rollout 时间。显存是采样窗口内单张 GPU 的最大使用量，包含模型与 Isaac Sim，采样可能遗漏瞬时峰值。

* R07 的 1,012.331 秒从**首个 World ready 到最后一个 World 完成**计算，其他 World 可能在期间仍在初始化；首个 World 发起到最后 World 完成是 1,744.686 秒（29 分 05 秒）。其他行从全体环境 ready 后开始 rollout 计时，不含初始化。R07 的初始化与 rollout 有重叠。

R01 的 action 顺序与夹爪单位错误，吞吐仅对应当时的动作，成功率不能用于评价模型。R04 的单次相机读取会返回旧画面；R05 使用 camera8，且 candidate 检查与 R04 不同。R06-DLAA 完成采集后发生关闭超时，launcher exit 1；R06-FXAA exit 0。独立图像检查中 DLAA 的 head 视图出现局部残影；FXAA 的固定动作和 reset 三视图检查 15/15 通过。R07 沿用 DLAA，未单独完成相同图像检查。reset_dr_fast 接受未通过稳定性检查的初始布局；物体碰撞弹起可能触发 General pickup 的 10 cm 抬升判据。

R06 的 DLAA、FXAA 各一轮，闭环轨迹不同。相同 rank、lane、首 episode、layout 和 simulator seed 配对的 128 个 episode 中，DLAA 成功 79 个，FXAA 成功 52 个；目前不能确定图像模式对整体成功率差异的因果贡献。R07 的独立 driver 与完整 RLinf EnvWorker 的逐轨迹等价尚未验证。

证据目录均在 bd 的 /liuke/dexmalharness/operations/ 下。

| 编号 | 原始证据 |
| --- | --- |
| R01 | robodojo-shared-world-20261201/boss/real-rollout-w2l16-20261202/README.md |
| R02 / R03 | robodojo-ckpt80000-rollout-20261202/run-eager16-retry1/result.json、run-eager8-retry1/result.json |
| R04 | robodojo-general-pickup-rlinf-20261202/baseline-lane8-recovery-01/world2-lane8/result.json |
| R05 | robodojo-camera8-stateonly-8gpu-20261203/run/result.json |
| R06 | robodojo-r06-20261203/RESULTS-FXAA.md 和 attempt-4、attempt-5 下的 run/result.json |
| R07 | robodojo-r07-20261203/attempt-2/summary.json |

## 二、项目组织

### Repository 的 fork 和代码基线

![RoboDojo rollout 项目的 fork、分支基线与运行依赖关系](assets/robodojo-project-lineage.svg)

图中实线表示 GitHub fork，虚线表示分支选择的代码基线或同一仓库内的分支派生，运行时调用单独标注。两条 RoboDojo 和 RLinf fork 链相互独立，二者之间通过 runtime 接口协作。

- [RLinf/RLinf](https://github.com/RLinf/RLinf) 是 [guozhen1997/RLinf](https://github.com/guozhen1997/RLinf) 和 [gpulost/RLinf](https://github.com/gpulost/RLinf) 的共同 fork 上游。PR #1930 来源于前者；我们的实验分支基于该 PR 的历史 head [7e9e09da](https://github.com/guozhen1997/RLinf/commit/7e9e09da76c40f69cf8d121bf4f820b0a07a1f24)，这是一条代码基线关系。
- [RoboDojo-Benchmark/RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) → [RLinf/RoboDojo](https://github.com/RLinf/RoboDojo) → [gpulost/RoboDojo](https://github.com/gpulost/RoboDojo) 是 GitHub fork 链。PR 历史依赖锁指定 runtime 基线 [6d76a0c](https://github.com/RLinf/RoboDojo/commit/6d76a0c4a49a7a47bf5ee3924de2ccd7ecb8a8b7)；它包含上游 RoboDojo 代码及额外 patch。
- dexbotic-open 的 80000 推理分支从同仓库的 zrt/dm_sft_20260929 派生；dexmalharness 是独立项目，提供 policy wrapper。checkpoint-80000 是内部 BOS 权重，不是 repository；模型代码和权重保留在内部。

### Rollout 时的调用关系

~~~text
                    AIHC Job / Isaac Sim 5.1
                              │
      RLinf coordinator / EnvWorker + policy adapter
              │                              │
      RoboDojo runtime                  policy80000 wrapper
       World × lane                           │
              │                       dexbotic-open DM05
      assets + layout                  checkpoint-80000
~~~

| 项目 | 基线、实测版本与作用 |
| --- | --- |
| [gpulost/RLinf](https://github.com/gpulost/RLinf/tree/codex/r07-independent-worlds-20261203) | 基于 [PR #1930](https://github.com/RLinf/RLinf/pull/1930) 源分支 guozhen1997:feature/hetero_env_rl 的历史 head [7e9e09da](https://github.com/RLinf/RLinf/commit/7e9e09da76c40f69cf8d121bf4f820b0a07a1f24)，加入 rollout adapter、初始化和独立 World driver。R06 实测 [9140613d](https://github.com/gpulost/RLinf/commit/9140613d0e81922f8e916852b7071e0cce1aa06b)，R07 实测 [e017bc1c](https://github.com/gpulost/RLinf/commit/e017bc1c84fc10117c1905f0f3d3a221be635bbd)。后续 [2bc982ea](https://github.com/gpulost/RLinf/commit/2bc982eadb92bd444f202d8bdac2a860be67c2df) 增加初始化参数，尚未用新参数做 8 卡完整测试。 |
| [gpulost/RoboDojo](https://github.com/gpulost/RoboDojo/tree/codex/r06-fast-reset-zero-delay-20261203) | 基于 RLinf/RoboDojo runtime 6d76a0c，并包含 RoboDojo 原项目内容。它提供 robodojo_runtime、Isaac Sim World 与数据采集 bridge。R07 实测 [1a4e539](https://github.com/gpulost/RoboDojo/commit/1a4e5391a7abe978959d5a3ac5a07c65bb1cb42b)，R06-FXAA 实测 [4ea68cf](https://github.com/gpulost/RoboDojo/commit/4ea68cf04119c6e057d004aea6c2dfa87adeaa77)。vendor 来源与补丁见仓库 robodojo_runtime/SOURCE_LOCK.txt。 |
| [dexbotic-open](https://gitlab.dexmal.com/robotics/dexbotic-open/-/tree/codex/robodojo-80000-ae-inference-20261202) | 内部模型仓库，R06/R07 实测 commit 8ba3940a4216bd124104bfd5ad34daf9db12fc27，从 zrt/dm_sft_20260929 基线增加可选 Qwen3.5 batch 和 Action Expert velocity CUDA Graph。实测采用 eager B4、velocity graph 关闭。 |
| [gpulost/dexmalharness](https://github.com/gpulost/dexmalharness/tree/main/operations/robodojo-policy-diagnostics) | 提供 [policy80000.py](https://github.com/gpulost/dexmalharness/blob/313a0cdcd9d2781335fd016251ef445d93072099/projects/robodojo-policy-diagnostics/checkpoint-80000/policy80000.py) 和诊断控制器；wrapper 负责三路 RGB、native state 与 action 的格式适配及反变换。实测运行副本 SHA256 与该文件一致。 |

RLinf adapter 从 SFT80000_MODEL_SOURCE 加载模型仓库，从 SFT80000_WRAPPER 加载 wrapper，从 SFT80000_CHECKPOINT 加载权重。R07 的 r07_coordinator.py 位于 RLinf 仓库，启动 8 个 rank；每 rank 有两个独立 World driver 和一份共享 policy。该入口直接调用 RoboDojo VectorEnv，使用 RLinf policy adapter。

### 各项目的主要改动与开关

| 项目 | 相对基线的改动 | R06 / R07 的使用方式 |
| --- | --- | --- |
| RLinf | 增加 shared World 对接、每 lane 的 action 执行 mask、RoboDojo observation/action 适配、GPU 绑定及每批 action hash 核验。 | R06 使用 sft80000_driver.py，8 个环境 rank 并行初始化，SFT80000_PARALLEL_INIT=1、SFT80000_LANES_PER_WORLD=8。同卡两个 World 的 batch 在返回前汇合。 |
| RLinf | 增加独立 World driver，每个 World 各自接收 policy action、step 和部分 reset；同卡共享一个 policy 请求队列。 | R07 用 r07_coordinator.py。实测 e017bc1c 将 16 个 World 按 7.5 秒间隔错峰发起；768/768 个 action hash 匹配，有 340 次记录支持同卡 World 独立推进。 |
| RLinf | 新增 --world-init-mode。 | staggered_world 是 R07 原错峰顺序，默认使用；parallel_rank 让 8 个 rank 并行，同卡第二个 World 等第一个完成首次 reset 与首帧。两个模式都使用 R07 独立 rollout。此处的 parallel_rank 只近似 R06 初始化节奏，R06 本身使用不同的同步 EnvWorker。新参数只做过 CPU 合同测试。 |
| RoboDojo runtime | 每个 World 中放 8 条共享 lane，隔离各 lane 的控制、reward、碰撞和部分 reset；General pickup 预分配跨 55 个 layout 的 181 个物体变体。 | shared_world: true、shared_world_lanes_per_world: 8，通过 runtime bridge 创建两个 World。R06/R07 使用每卡两个独立 Isaac 进程。 |
| RoboDojo runtime | reset_dr_fast 直接按抽取的 layout_id 和 sim_seed 替换对应 lane 的物体、机器人、控制器及 reward 状态，不启动 candidate 或执行稳定化步骤。 | shared_world_reset_mode: reset_dr_fast。同时结束的 lane 按 World 分组；shared_world_reset_concurrency: 1 控制同卡 reset 和首次冷渲染，不限制普通 World step。 |
| RoboDojo runtime | zero-delay 使用同步渲染并从 head、左右腕三个 tiled product 各读取一次；提供 FXAA 选项和独立的 post-ACK 退出预算。 | shared_world_capture_mode: zero_delay、两个 extra-reads 均为 0。R06-FXAA 指定 shared_world_zero_delay_aa_mode: FXAA；R07 原实测为 DLAA。 |
| dexbotic-open | 提供 batch request 和可选 AE velocity CUDA Graph；checkpoint-80000 无自回归 CoT。 | SFT80000_BATCH_SIZE=4、SFT80000_VELOCITY_GRAPH=0。R06/R07 使用 eager B4，FP32 权重、BF16 autocast 和 10 次 diffusion steps；CUDA Graph 和 sampled CoT 未启用。 |
| dexmalharness | 提供 checkpoint-80000 的模型加载、三相机和 14 维 state/action 转换 wrapper。 | 使用下述路径和 SHA256，通过 RLinf sft80000_ext.py 调用；权重由 checkpoint 路径提供。 |

R05 使用 candidate 进程准备场景，R06 的 fast reset 跳过每次新建 Isaac 和稳定化。R06-DLAA 中 667 次 World reset 平均 0.378 秒；同 World、两 lane 的原 reset 独立 profile 约 58.45 秒。测量工况不同，不能作为严格配对的单次 reset 加速比。R05→R06-FXAA 的完整 rollout 从 6,402.00 秒变为 1,038.87 秒，配置同时改变了 reset、相机采集和初始化，且 episode 轨迹不同。

### 单 World 多环境的来源

[RoboDojo 原项目的 IsaacRLEnv](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/36bfcb7/env/environment/isaac/isaac_rl_env.py#L19-L41) 已经通过一个 scene 及 environment cloning 在单个 Isaac 进程中创建多个环境。[原项目 batch evaluator](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/36bfcb7/src/eval_client/eval_env.py#L208-L250) 将一批环境用于评测，并以整批方式 reset。这里的基础向量化能力来自 RoboDojo 和 Isaac，而不是本次从零创建。

[PR #1930 的 adapter](https://github.com/guozhen1997/RLinf/blob/7e9e09da76c40f69cf8d121bf4f820b0a07a1f24/rlinf/envs/sim/robodojo/robodojo_env.py#L15-L33) 把 RLinf 接到 RoboDojo；其历史版本的[依赖锁](https://github.com/guozhen1997/RLinf/blob/7e9e09da76c40f69cf8d121bf4f820b0a07a1f24/requirements/embodied/envs/robodojo-override.txt#L1-L8)指定 RLinf/RoboDojo runtime 6d76a0c。在[这个 runtime 的默认实现](https://github.com/RLinf/RoboDojo/blob/6d76a0c4a49a7a47bf5ee3924de2ccd7ecb8a8b7/robodojo_runtime/bridge.py#L560-L575)中，NativeEnv 的 num_envs 固定为 1，VectorEnv 的各 slot 分别启动子进程。因此 PR 的向量接口本身不等于 R06/R07 所用的一个 World 内多个 lane。

本次修改让该 runtime 的一个长期 Isaac World 承载多个 lane，并支持 RLinf 训练所需的 lane 级动作、状态隔离和部分 reset；每个 GPU 仍有两个独立 World 进程。具体补丁和早期设计见 [shared World 说明](../../../../contrib/robodojo_shared_world/README.md)。

## 三、R06 和 R07 的复现方法

实验入口和配置模板已整理到 [dexmalharness/main 的 robodojo-r06-r07-rollout 目录](https://github.com/gpulost/dexmalharness/tree/main/operations/robodojo-r06-r07-rollout)。README 是该入口的完整使用说明。归档脚本是对历史脚本的参数化整理，已做配置与离线检查，**尚未使用归档版重新进行 8 卡 rollout**；历史结果不能当作归档版的实机验证。

### 准备运行环境

历史 R06/R07 均使用单节点 8 张 RTX PRO 6000、每卡 2 World × 8 lane、一个 policy stage、48 次 decision 和最多 50 个 action/decision，不执行 PPO。R06-FXAA 使用 8 rank 并行初始化，R07-DLAA 使用 16 个 World 在约两分钟内错峰启动、独立推进。两者使用 eager B4、reset_dr_fast 和 zero-delay 单次读帧，图像 AA 不同。

历史 R07 Job 使用 175 CPU、1,800 GiB 内存和 128 GiB shared memory，队列为 aihcq-qwsdq6rjvse5。使用下列历史镜像并在 Job 内启用 graphics 和 compute：

~~~text
ccr-2ff5lkkz-vpc.cnc.bj.baidubce.com/dm/robodojo@sha256:16183f0d6350df2dc134b6e416094e9eee90a6f734e6b153911dc41fdd005868
~~~

由平台把工作区以读写方式挂载到通用路径 /mnt/robodojo-workspace；设置环境变量本身不会创建挂载。需要事先准备有权限访问的模型源码、wrapper、完整 checkpoint 和 RoboDojo assets。模型源码、checkpoint、数据集、环境 archives、凭证和运行结果均留在 Git 仓库之外。

| 实验 | RLinf commit | RoboDojo runtime commit | 图像 / reset |
| --- | --- | --- | --- |
| R06-FXAA | 9140613d0e81922f8e916852b7071e0cce1aa06b | 4ea68cf04119c6e057d004aea6c2dfa87adeaa77 | zero-delay FXAA / reset_dr_fast |
| R07-DLAA | e017bc1c84fc10117c1905f0f3d3a221be635bbd | 1a4e5391a7abe978959d5a3ac5a07c65bb1cb42b | zero-delay DLAA / reset_dr_fast |

模型源码使用内部 dexbotic-open commit 8ba3940a4216bd124104bfd5ad34daf9db12fc27，policy80000.py wrapper 的 SHA256 是 effba125b75ea8a7cf4c101d575ddebabc4baabb36adce7bebd88194d5425900。launcher 会检查源码 commit、工作区和 wrapper hash，也会检查 model.safetensors 是否存在；**它不确认 checkpoint 身份**，运行前须用可信的内部 manifest 单独核验完整 checkpoint。历史记录没有提供 model.safetensors 的 SHA256。

将代码 checkout 到挂载工作区。以下为示例，私有 repository 需要相应访问权限：

~~~bash
export ROBODOJO_WORKSPACE=/mnt/robodojo-workspace
mkdir -p "$ROBODOJO_WORKSPACE/code" "$ROBODOJO_WORKSPACE/results"
cd "$ROBODOJO_WORKSPACE/code"
git clone git@github.com:gpulost/dexmalharness.git
git clone git@github.com:gpulost/RLinf.git rlinf
git clone git@github.com:gpulost/RoboDojo.git robodojo
git -C rlinf worktree add --detach ../rlinf-r06 9140613d0e81922f8e916852b7071e0cce1aa06b
git -C rlinf worktree add --detach ../rlinf-r07 e017bc1c84fc10117c1905f0f3d3a221be635bbd
git -C robodojo worktree add --detach ../robodojo-r06 4ea68cf04119c6e057d004aea6c2dfa87adeaa77
git -C robodojo worktree add --detach ../robodojo-r07 1a4e5391a7abe978959d5a3ac5a07c65bb1cb42b
cd "$ROBODOJO_WORKSPACE/code/dexmalharness"
~~~

历史镜像本身不足以还原完整环境。还需从内部工作区取得与历史校验值匹配的 venv.tar、Triton wheel、kit.tar 和 Kit 文件 manifest。若 Job 尚未恢复这些依赖，可使用归档的 bootstrap：

~~~bash
export BASE_PYTHON=/path/to/image/python
export VENV_ARCHIVE=/path/to/private/venv.tar
export TRITON_WHEEL=/path/to/private/triton.whl
export KIT_ARCHIVE=/path/to/private/kit.tar
export KIT_FILES_MANIFEST=/path/to/private/kit-files.sha256
export KIT_EXTENSIONS_DIR=/path/to/active/kit/extensions
bash operations/robodojo-r06-r07-rollout/bootstrap.sh
~~~

bootstrap 校验历史 archives 和 Kit 文件 hash，恢复 Python 环境及 Triton overlay，并检查 Python package 版本；它不会下载 archives 或启动 GPU 实验。它要求镜像已有 NVIDIA Vulkan ICD。实际版本包括 Python 3.11、PyTorch 2.7.0+cu128、Triton 3.5.1、Ray 2.60.1、Transformers 5.3.0、Isaac Sim 5.1.0.0 和 IsaacLab 0.54.3。

### 启动 R06 和 R07

在 dexmalharness 仓库根目录运行。下面的 private 和 assets 路径为示例，须指向实际输入；输出目录必须不存在且 GPU 空闲。R06 和 R07 分别使用不同 commit 的 checkout。

~~~bash
export MATRIX_RLINF_ROOT="$ROBODOJO_WORKSPACE/code/rlinf-r06"
export MATRIX_RUNTIME_ROOT="$ROBODOJO_WORKSPACE/code/robodojo-r06"
export MATRIX_PYTHON=/tmp/robodojo-rlinf-recovery-20261202/bin/python
export MATRIX_TRITON_OVERLAY=/tmp/robodojo-triton-recovery-20261202/overlay
export ROBODOJO_ASSETS_ROOT="$ROBODOJO_WORKSPACE/assets"
export SFT80000_MODEL_SOURCE="$ROBODOJO_WORKSPACE/private/dexbotic-open"
export SFT80000_WRAPPER="$ROBODOJO_WORKSPACE/private/policy80000.py"
export SFT80000_CHECKPOINT="$ROBODOJO_WORKSPACE/private/checkpoint-80000"
bash operations/robodojo-r06-r07-rollout/run.sh r06-fxaa "$ROBODOJO_WORKSPACE/results/r06-new"

export MATRIX_RLINF_ROOT="$ROBODOJO_WORKSPACE/code/rlinf-r07"
export MATRIX_RUNTIME_ROOT="$ROBODOJO_WORKSPACE/code/robodojo-r07"
bash operations/robodojo-r06-r07-rollout/run.sh r07 "$ROBODOJO_WORKSPACE/results/r07-new"
~~~

脚本检查输入与版本，生成只替换路径的 YAML，采集 memory 样本，保存日志和 exit 状态，并设置 12 小时 timeout。R06 调用 RLinf 的 sft80000_run.sh 和 sft80000_driver.py；R07 调用 r07_coordinator.py 和 r07_runner.py。运行前请确认有足够内存、所有资源与输入齐备，且输出目录未被其他进程使用。

R07 的结果可用归档工具汇总；输出文件不能预先存在：

~~~bash
python3 operations/robodojo-r06-r07-rollout/summarize_r07.py \
  "$ROBODOJO_WORKSPACE/results/r07-new" \
  --output "$ROBODOJO_WORKSPACE/results/r07-new/summary.json"
~~~

R07 汇总工具对历史记录生成的 18 个字段已与原 summary 对照一致；原 summary 还有 6 个手工补充字段。更多输入、bootstrap 和核验说明见 [dexmalharness README](https://github.com/gpulost/dexmalharness/blob/main/operations/robodojo-r06-r07-rollout/README.md)。

## 四、输出、指标与结果核对

R06 检查 attempt 目录的 exit、rollout.log 和 run/result.json。R07 检查 attempt/exit 为 0、run/complete.json 的 8 个 rank 退出状态、16 个 World 的 world JSONL，以及 policy JSONL 中的 action hash。历史汇总在 bd /liuke/dexmalharness/operations/robodojo-r07-20261203/attempt-2/summary.json，其中 16 × 48 = 768 个 World batch、6,144 个 lane decision，768/768 个 action hash 配对成功。历史 summarize.py 固定读取 attempt-2，新运行需先复制并调整输入路径，不能不改路径直接用于新结果。

有效 env-step 汇总每个 lane 实际执行的 action 数，不把 episode 提前结束后未执行的动作算进去。R06 的 rollout 时间从各 rank ready 后开始；R07 的口径从第一个 World ready 到最后一个 World 完成，因此其他 World 的剩余初始化可能与该时间重叠。分别用该边界对应的秒数计算 chunk/s 和 env-step/s，不能把 R07 的初始化重叠误认为全部初始化开销为零。

两项完整实验分别使用不同的调度与图像 AA 设置；环境轨迹和成功数也会变化。一次性速度结果不保证其他机器、资源负载、驱动和资产版本相同。reset_dr_fast 不过滤不稳定初态，采集成功数量不能替代严格场景有效性检查或人工质量评估。

### 实验入口脚本的位置

| 内容 | 位置 | 归档状态 |
| --- | --- | --- |
| R06/R07 外层入口、模板、环境恢复及结果汇总 | [dexmalharness/main/operations/robodojo-r06-r07-rollout](https://github.com/gpulost/dexmalharness/tree/main/operations/robodojo-r06-r07-rollout) | 已归档为参数化脚本；使用离线检查，尚未重新进行实机 rollout。 |
| R06 核心 driver | [sft80000_run.sh](https://github.com/gpulost/RLinf/blob/9140613d0e81922f8e916852b7071e0cce1aa06b/examples/embodiment/tools/robodojo_matrix_adapter/sft80000_run.sh) → [sft80000_driver.py](https://github.com/gpulost/RLinf/blob/9140613d0e81922f8e916852b7071e0cce1aa06b/examples/embodiment/tools/robodojo_matrix_adapter/sft80000_driver.py) | 已提交到 gpulost/RLinf。 |
| R07 核心 driver | [r07_coordinator.py](https://github.com/gpulost/RLinf/blob/e017bc1c84fc10117c1905f0f3d3a221be635bbd/examples/embodiment/tools/robodojo_matrix_adapter/r07_coordinator.py) 和同目录 r07_runner.py | 已提交到 gpulost/RLinf。 |
| 历史原始入口和证据 | bd /liuke/dexmalharness/operations/robodojo-r06-20261203/ 和 robodojo-r07-20261203/；环境恢复档案在内部工作区 | 保留当时的原始脚本、YAML 和结果；归档入口已参数化路径。 |

除了这些代码，复现仍需要内部模型源码、checkpoint、assets 和环境 archives；它们不随 repository 发布。
