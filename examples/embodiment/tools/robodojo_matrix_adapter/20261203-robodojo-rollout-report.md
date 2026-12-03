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

证据目录均在 bd 的 /liuke/operations/ 下。

| 编号 | 原始证据 |
| --- | --- |
| R01 | robodojo-shared-world-20261201/boss/real-rollout-w2l16-20261202/README.md |
| R02 / R03 | robodojo-ckpt80000-rollout-20261202/run-eager16-retry1/result.json、run-eager8-retry1/result.json |
| R04 | robodojo-general-pickup-rlinf-20261202/baseline-lane8-recovery-01/world2-lane8/result.json |
| R05 | robodojo-camera8-stateonly-8gpu-20261203/run/result.json |
| R06 | robodojo-r06-20261203/RESULTS-FXAA.md 和 attempt-4、attempt-5 下的 run/result.json |
| R07 | robodojo-r07-20261203/attempt-2/summary.json |

## 二、项目组织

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
| [gpulost/dexmalharness](https://github.com/gpulost/dexmalharness/tree/codex/general-pickup-controller-20261202) | 提供 [policy80000.py](https://github.com/gpulost/dexmalharness/blob/313a0cdcd9d2781335fd016251ef445d93072099/projects/robodojo-policy-diagnostics/checkpoint-80000/policy80000.py) 和诊断控制器；wrapper 负责三路 RGB、native state 与 action 的格式适配及反变换。实测运行副本 SHA256 与该文件一致。 |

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

## 三、R06 和 R07 复现前准备

以下步骤针对原 AIHC 环境。需要可访问内部 GitLab、容器镜像、BOS checkpoint 和 RoboDojo assets 的账号。原 R07 Job 是单机 8 张 RTX PRO 6000、175 CPU、1,800 GiB 内存和 128 GiB shared memory；队列为 aihcq-qwsdq6rjvse5。R07 job.json 中记录的镜像是：

~~~text
ccr-2ff5lkkz-vpc.cnc.bj.baidubce.com/dm/robodojo@sha256:16183f0d6350df2dc134b6e416094e9eee90a6f734e6b153911dc41fdd005868
~~~

GPU Job 中须启用 graphics 和 compute。bd 的 /liuke 被挂载为 Job 内 /dexmal-jingxinghui-data。以下路径均为 Job 内路径；在其他环境复现需要相应更换挂载、启动脚本和配置中的绝对路径。Job、代码和输入的访问权限需预先具备，下面的命令本身不会申请 Job。

| 输入 | Job 中实际位置 |
| --- | --- |
| R06 RLinf，9140613d | /dexmal-jingxinghui-data/operations/robodojo-r06-20261203/source-rlinf |
| R06 FXAA runtime，4ea68cf | /dexmal-jingxinghui-data/operations/robodojo-r06-20261203/aa-fix-runtime |
| R07 RLinf 仓库，实测 e017bc1c | /dexmal-jingxinghui-data/operations/robodojo-r07-20261203/rlinf |
| R07 runtime，1a4e539 | /dexmal-jingxinghui-data/operations/robodojo-r07-20261203/runtime |
| dexbotic-open，8ba3940 | /dexmal-jingxinghui-data/operations/robodojo-ckpt80000-rollout-20261202/source-model |
| policy wrapper | /dexmal-jingxinghui-data/operations/robodojo-ckpt80000-eval-20261202/policy80000.py |
| 模型权重 | /dexmal-jingxinghui-data/operations/robodojo-ckpt80000-eval-20261202/checkpoint-80000 |
| General pickup 资产 | /dexmal-jingxinghui-data/operations/robodojo-general-pickup-full-assets-20261202 |

checkpoint 的 BOS 源是 bos:/dexmal-aa-zrt-data/share/to_wq/dm/user_checkpoints/dm05_sft/dm05-1009-robodojo-sim-collection-19tasks-20261111-20261112/checkpoint-80000。模型原始训练配置在 [dexbotic-open](https://gitlab.dexmal.com/robotics/dexbotic-open/-/blob/zrt/dm_sft_20260929/playground/dm05/sft/dm05_1009_sft_robodojo_sim_amp_multi_flow_collection_19tasks_20261111.py)。wrapper 实测副本 SHA256 为 effba125b75ea8a7cf4c101d575ddebabc4baabb36adce7bebd88194d5425900；资产应包含全部 55 个 layout 及其依赖。

镜像还需要恢复 Job 本地的 Python、Triton overlay 与 Kit 扩展。历史恢复脚本读取同一 PFS 中的 venv.tar、Triton wheel 和 kit.tar，并校验其 hash；它不启动 GPU 实验：

~~~bash
bash /dexmal-jingxinghui-data/operations/robodojo-shared-world-20261201/boss/matrix-node-bootstrap-20261202/bootstrap.sh
~~~

成功时日志包含 READY matrix venv, overlay, two Kit packages。实际版本为 Python 3.11、PyTorch 2.7.0+cu128、Triton 3.5.1、Ray 2.60.1、Transformers 5.3.0、Isaac Sim 5.1.0.0、IsaacLab 0.54.3、flash-linear-attention 0.5.2。脚本及其 archives 属于原 PFS，容器本身不保证包含它们；无原挂载时需准备等价环境和对应资产。历史 R07 环境验证日志为 bd /liuke/operations/robodojo-r07-20261203/bootstrap.log。

### R06-FXAA

R06-FXAA 使用上述历史 source-rlinf 和 aa-fix-runtime，配置位于 /dexmal-jingxinghui-data/operations/robodojo-r06-20261203/config-fxaa.yaml。启动脚本会检查 checkout SHA、工作区清洁状态与 GPU 空闲情况，并拒绝复用已领取的 attempt。下面的 attempt 名称必须尚未使用：

~~~bash
R06_ROOT=/dexmal-jingxinghui-data/operations/robodojo-r06-20261203
bash "$R06_ROOT/run-fxaa.sh" attempt-999
~~~

脚本固定每卡 2 World × 8 lane，8 个 rank 并行启动；同卡 reset 与首次冷渲染并发度为 1。使用 eager B4、50 action chunk、48 次 decision、General pickup、reset_dr_fast 和 zero-delay FXAA。脚本的 SFT80000_CHECKPOINT 指向 checkpoint-80000；配置中其他用于通用框架的 model_path 不代表当前 policy 使用 checkpoint-1250。运行后的 rollout.log、exit、phases 和 run/result.json 保存在对应 attempt 目录。要迁移到新目录，应先复制脚本并调整其中 root、输入路径、hash 文件及配置，不能让新运行覆盖旧 attempt。

### R07 历史实测版本

R07 使用独立 World driver，每个 World 就绪后可以独立往前走，同 GPU 共用一个 policy 队列；16 个 World 按 7.5 秒间隔发起。R07 原始配置为 DLAA。注意：历史 start-rollout.sh 要求 RLinf HEAD 是 e017bc1c，而当前共享 checkout 已更新到 2bc982ea，直接执行旧脚本会在版本检查处失败。以下创建一个新的隔离目录与 detached worktree，不改动现有 checkout 或覆盖历史结果。在 Job 内执行，其中 MY_RUN 请换成唯一名称：

~~~bash
set -euo pipefail
base=/dexmal-jingxinghui-data/operations
src="$base/robodojo-r07-20261203"
run="$base/robodojo-r07-repro-MY_RUN"
mkdir -m 700 "$run"
git -C "$src/rlinf" worktree add --detach "$run/rlinf" e017bc1c84fc10117c1905f0f3d3a221be635bbd
ln -s "$src/runtime" "$run/runtime"
cp "$src/config.yaml" "$src/memory-sampler.py" "$src/start-rollout.sh" "$run/"
printf '%s\n' e017bc1c84fc10117c1905f0f3d3a221be635bbd > "$run/rlinf.sha"
printf '%s\n' 1a4e5391a7abe978959d5a3ac5a07c65bb1cb42b > "$run/runtime.sha"
python3 - "$run/start-rollout.sh" "$run" <<'PY'
from pathlib import Path
import shlex
import sys
script = Path(sys.argv[1])
lines = script.read_text().splitlines()
indices = [i for i, line in enumerate(lines) if line.startswith('root=')]
if len(indices) != 1:
    raise SystemExit('expected exactly one root assignment')
lines[indices[0]] = 'root=' + shlex.quote(sys.argv[2])
script.write_text('\n'.join(lines) + '\n')
PY
bash "$run/start-rollout.sh" attempt-1
~~~

以上脚本仍使用原 checkpoint、模型源码、wrapper、assets 和本地 Python 的绝对路径，并会校验 runtime、RLinf、模型 commit 及 wrapper SHA256；需先确认这些路径就绪且 GPU 空闲。配置文件中通用 save_dir 的历史路径会被 R07 driver 在创建 VectorEnv 前覆盖。不要在工作区有未提交变更的 runtime checkout 上运行旧脚本，否则清洁检查会失败。

新版 RLinf 2bc982ea 起，r07_coordinator.py 增加 --world-init-mode staggered_world 或 parallel_rank，示例和环境变量见 [RoboDojo 使用说明](README-RoboDojo.md)。这两个选项属于新版独立 World driver；parallel_rank 只是 R06 风格的初始化，不是历史 R06 EnvWorker。该新增参数通过 CPU 合同测试，尚无新版的 8 卡完整性能结果；复现表格 R07 应使用上面的历史版本。

## 四、输出、指标与结果核对

R06 检查 attempt 目录的 exit、rollout.log 和 run/result.json。R07 检查 attempt/exit 为 0、run/complete.json 的 8 个 rank 退出状态、16 个 World 的 world JSONL，以及 policy JSONL 中的 action hash。历史汇总在 bd /liuke/operations/robodojo-r07-20261203/attempt-2/summary.json，其中 16 × 48 = 768 个 World batch、6,144 个 lane decision，768/768 个 action hash 配对成功。历史 summarize.py 固定读取 attempt-2，新运行需先复制并调整输入路径，不能不改路径直接用于新结果。

有效 env-step 汇总每个 lane 实际执行的 action 数，不把 episode 提前结束后未执行的动作算进去。R06 的 rollout 时间从各 rank ready 后开始；R07 的口径从第一个 World ready 到最后一个 World 完成，因此其他 World 的剩余初始化可能与该时间重叠。分别用该边界对应的秒数计算 chunk/s 和 env-step/s，不能把 R07 的初始化重叠误认为全部初始化开销为零。

两项完整实验分别使用不同的调度与图像 AA 设置；环境轨迹和成功数也会变化。一次性速度结果不保证其他机器、资源负载、驱动和资产版本相同。reset_dr_fast 不过滤不稳定初态，采集成功数量不能替代严格场景有效性检查或人工质量评估。
