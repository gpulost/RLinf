# 在 RLinf 中运行 RoboDojo Shared World fast reset

本配置按任务名启动一个 World，默认由两个 ARX-X5 lane 共享。两个 lane 运行同一任务，各自从指定 eval seed 的目录抽取保存的 layout 和 simulation seed。验证使用 RoboDojo runtime `44d565ced6c4c8f88a39a1295e8b68d1237619dc`。[Runtime 版本](https://github.com/gpulost/RoboDojo/commit/44d565ced6c4c8f88a39a1295e8b68d1237619dc)

在 RLinf checkout 设置 `ROBODOJO_ASSETS_ROOT`，指向含 `Assets/` 的授权目录。任务依赖材质缓存时，设置 `ROBODOJO_ISAAC_MDL_CACHE`。两条路径均须在实际 simulator worker 中可读。准备与训练配置相符的 checkpoint 和 normalization statistics 后，可在标准 PPO 入口为 train 和 eval 追加同一份 Hydra 配置。

```bash
bash examples/embodiment/run_embodiment.sh robodojo_put_bottles_into_dustbin_ppo_openpi_pi05 ALOHA \
  +env@env.train=robodojo_shared_world_fastreset \
  +env@env.eval=robodojo_shared_world_fastreset \
  +robodojo_task=insert_key \
  actor.model.model_path="$POLICY_CHECKPOINT"
```

示例使用 `insert_key`。替换 `robodojo_task` 即可选择已安装的其他任务。根据任务输入准备官方资源或显式条件资源。固定版本的 GPU 矩阵中，51 个配置使用官方输入，另有 3 个配置需要显式材质或派生物理输入。[逐任务条件和复现入口](https://github.com/gpulost/dexmalharness/tree/main/operations/robodojo-phase1-task-matrix-20261204)

每个 stage 的环境数应为每个 World 的 lane 数的整数倍。`layout_rng_seed` 默认跟随各自环境的 `seed`，可分别覆盖 `env.train.task_config.layout_rng_seed` 和 `env.eval.task_config.layout_rng_seed` 来区分两个随机流。基础 PPO 配置使用 `use_custom_reward=true`，按相对成功奖励计分。要获取 native task reward，可将对应 split 的 `use_custom_reward` 设为 `false`。

固定 eval 回放需另外传入 `env.eval.task_config.random=false` 和 `env.eval.seeds_path=/absolute/path/to/seeds.json`。例如，`{"insert_key":{"success_seeds":[0,1]}}` 选择该任务在所选 `eval_seed` 下按文件数字后缀排序后的第 0、1 项。请按实际安装的 layout 池核对索引。原 bottles benchmark 的内置清单只列出 `put_bottles_into_dustbin`。名字带 `_random` 的 task 也可以固定回放。

fast reset 在 `random=true` 时会从完整 layout 池中抽样。若此时为当前任务提供非空 `success_seeds`，adapter 会在创建 simulator 前报错并给出两种可用配置。回放模式接受非负整数索引。旧版转换会把 JSON 的 `0.9` 读为索引 0，把 `true` 读为索引 1。迁移这类清单时请按已安装的 layout 核对实际意图并填写相应整数。RLinf 先按环境的 base seed 打乱清单，再按 worker 和 group 分配。每个 worker 都需要有足够索引组成一批完整的 group。

### 标准 PPO 的有界 World 日志监控

在需要以 Kit Error/Fatal 中止 World 的 PPO 运行中，可为 train 和 eval 选择 `robodojo_shared_world_fastreset_rolling`。此配置继承上面的 fast reset 参数，仅增加日志监控。配对测试的 RoboDojo runtime 为 `0ee1675e64e97452314b9bf6a98bba93fe95dbc7`。每个运行节点须能访问调用者指定的私有绝对目录；请事先创建该目录并限制访问权限。[Runtime 配置及故障语义](https://github.com/gpulost/RoboDojo/blob/0ee1675e64e97452314b9bf6a98bba93fe95dbc7/docs/world-log-gate.md)

```bash
export ROBODOJO_WORLD_LOG_ROOT=/absolute/private/path/for-this-run
bash examples/embodiment/run_embodiment.sh \
  robodojo_put_bottles_into_dustbin_ppo_openpi_pi05 ALOHA \
  +env@env.train=robodojo_shared_world_fastreset_rolling \
  +env@env.eval=robodojo_shared_world_fastreset_rolling \
  +robodojo_task=insert_key actor.model.model_path="$POLICY_CHECKPOINT"
```

缺少 `ROBODOJO_WORLD_LOG_ROOT` 时 Hydra 配置解析报错。相对路径、缺失或不可写的目录会在创建 World 时失败。train、eval 和同一 split 下的多个 World 可共用这个根目录，各 supervisor 原子创建自己的私有 `world-*` 子目录。每个 World 的 stdout/stderr 原始片段合计最多 64 MiB，另有监控元数据。旧段会被轮转淘汰，World 关闭后保留的目录需按训练作业的日志保留策略管理。普通 `robodojo_shared_world_fastreset` 继续使用 runtime 默认行为。

监控从进程启动时接管继承的 stdout/stderr，并在每次 RPC 回复前检查两个流的 fence。已识别且在 fence 之前到达的 Kit Error/Fatal 会令该 World 失效。真实 supervisor 的 CPU 测试重放了 `messageBus` 队列创建 Error 和缺少 `AssetId` 的 Error，两者均在启动阶段被拒绝。单独写入 Kit 文件的同类消息不经过这两个流，CPU 对照中可以继续返回 step。需要完整 Kit 审核时，还需验证独立原始文件。[故障与文件边界测试](../../../../tests/unit_tests/robodojo/test_fastreset_rolling_preset.py)

历史单卡 GPU 小样本固定在 runtime `cde3197`，1 World × 1 lane，每次 2-action chunk，预热 3 次后各测 10 次。Ray adapter step（含 observation）平均耗时为关闭 gate 201.30 ms、开启 210.26 ms，增加约 4.45%。这组数据来自较早的完整日志模式；当前 rolling 配置的 PPO 吞吐尚无实测。另有真实 Isaac Sim 5.1 GPU 测试在 `3cc4f92` 验证了滚动日志和故障传播。[固定 GPU 实验记录](https://github.com/gpulost/dexmalharness/blob/be799d7b5ee87b364d901f276937ea533d453e22/operations/robodojo-kit-stream-diagnostic-20261205/README.md)

### 首次 observation 前的一次恢复

需要恢复启动故障时，使用上面的 rolling 配置，为 train 和 eval 分别追加 `env.train.task_config.shared_world_startup_retry=true` 和 `env.eval.task_config.shared_world_startup_retry=true`。默认关闭。将 `runner.logger.log_path` 和 `ROBODOJO_WORLD_LOG_ROOT` 指向实际 worker 可写的私有持久化目录，前者路径不含空格。每次尝试的每个 World 都获得独立原生 Kit 文件及 rolling 日志目录。

runtime 最多重建一次整个向量。触发条件包括特定启动、首次全量 reset 或首帧 timeout，以及符合完整监控证据的单条 Kit Error。原进程及其子进程须全部回收，每个 World 的 stdout、stderr 和原生 Kit 文件须通过核验。random 模式要求给定 `layout_rng_seed`，重放使用原始 lane 顺序和 seed。部分 reset、第二次 reset、topology/seed 查询、首次 observation 交付以及开始执行 action 都会关闭恢复窗口。训练期间异常仍通过原调用返回。成功 rollout 的原生文件需要在退出后单独审核。[配对 runtime 的完整恢复条件](https://github.com/gpulost/RoboDojo/blob/acc982defa4a02fcf522cf9eb289805d793cd4a2/docs/shared-world-initialization-budget.md#replacing-an-initial-world)

### 标准 PPO 入口的显式材质和质量配置

可以把私有选项放在 Hydra 配置目录的 `assets/approved.yaml`，通过标准 launcher 传给 train 和 eval。下方给出两个映射的格式。替换示例逻辑路径，仅保留本次任务授权的字段。材质名称取自已经验证并选定的 export，质量配置中的每个逻辑路径及其 source、receipt 必须和该树的 staging 记录一致。

```yaml
mdl_export_overrides:
  'Assets/Material/example.mdl': ${oc.env:APPROVED_MDL_EXPORT}
rigid_mass_profiles:
  'Assets/Object/example/object.usdz':
    source: ${oc.env:APPROVED_SOURCE}
    receipt: ${oc.env:APPROVED_RECEIPT}
```

将 `PRIVATE_CONFIG` 指向包含 `assets/` 的目录，`ROBODOJO_ASSETS_ROOT` 指向实际要在 worker 中使用的树。以下命令让 train 随机抽样，eval 按所选任务的清单回放，并在每个 epoch 后执行 eval。

```bash
bash examples/embodiment/run_embodiment.sh robodojo_put_bottles_into_dustbin_ppo_openpi_pi05 ALOHA \
  +env@env.train=robodojo_shared_world_fastreset \
  +env@env.eval=robodojo_shared_world_fastreset \
  "+robodojo_task=$ROBODOJO_TASK" \
  +assets@env.train.task_config=approved \
  +assets@env.eval.task_config=approved \
  env.eval.task_config.random=false \
  "env.eval.seeds_path=$REPLAY_MANIFEST" \
  "actor.model.model_path=$POLICY_CHECKPOINT" \
  runner.val_check_interval=1 \
  --config-dir "$PRIVATE_CONFIG"
```

在命令末尾追加 `--cfg job --resolve` 可查看两个 split 的实际配置。省略 `+assets@...` 使用对应 split 的默认资产选项。一个 split 中每个 World 都继承相同任务、资产映射和 eval seed；lane 各自保留 episode 和 reset 状态。

CPU 回归测试 `tests/unit_tests/robodojo/test_fastreset_ppo_launcher.py` 调用上述 shell launcher，以 `--cfg job --resolve --package env` 读取正式训练脚本输出，并逐项比对两个 split 的任务、模式、清单路径、材质和质量映射。另在 runtime `dd9fe2c` 上用后缀为 2、8、17、42 的四个临时 layout 文件核对了 `SeedManager` 和 `SharedWorld.reset`。回放索引 1 和 3 实际读取后缀 8 和 42。两种随机配置（无清单，或清单内 `success_seeds: null`）在相同 RNG 初态下均抽到索引 3、3，两个 lane 的 simulation seed 分别为 716771499 和 301508528。这次 CPU 检查在应用物理状态和获取相机图像处使用测试替身。

## 条件资产树的质量配置

使用已派生 collider 的资产树时，请在对应 train 或 eval 的 `task_config.rigid_mass_profiles` 中明确填写完整映射。v1 树使用树内 `asset-config.json` 的顶层 `rigid_mass_profiles`；legacy 树使用当前任务名下的同名字段。如果同一树用于 train 和 eval，两个 split 均要配置。每个逻辑资产都需要该树登记的绝对 `source` 和 `receipt` 路径。这些路径须在执行 staging 和使用该树的 worker 挂载命名空间中一致。

标准 adapter 在创建 World 前核对显式映射、登记的资产集合和质量回执 SHA256。Ray owner 会在自身进程中复核。缺少、错配或额外的 profile、缺失的配对清单、旧树没有授权当前任务、或质量回执内容改变均会中止启动。可信的 staging 记录和正确的数据挂载是前提，构建或移动私有树时应保留它的 `derived-provenance.json` 和 `asset-config.json`。若两份标记都已丢失，无法通过目录自动识别派生资产，需要从已验证的输入重新 staging。没有这些标记的标准官方资产树可直接使用；单独的材质选项文件也可以继续使用。

RoboDojo `dd9fe2c6613542effacfffd5ad43b81ae2556679` 提供公共校验函数。RLinf driver 和 Ray owner 均调用该函数。直接使用此版 runtime 的 `VectorEnv` 或 `NativeEnv` 也会在创建 World 前检查。安装旧版 `44d565c` 时，RLinf 使用随 adapter 附带的同版本校验函数副本；直接调用旧版 runtime 需要调用方自行校验。`task_config.source_root` 在没有独立 asset root 时也纳入检查。维护兼容模块时应与固定 runtime 的 `robodojo_runtime/managed_assets.py` 逐字节比对。[公共校验实现](https://github.com/gpulost/RoboDojo/blob/dd9fe2c6613542effacfffd5ad43b81ae2556679/robodojo_runtime/managed_assets.py)

## 在 GPU 上验证 local 和 Ray adapter

将 `REPO_PATH` 指向 RLinf checkout，设置 `EMBODIED_PATH="$REPO_PATH/examples/embodiment"`。在 Isaac Sim 5.1 的 Python 环境中确认可导入固定的 RLinf 和 runtime，然后提供两个新的私有输出目录。

```bash
for owner in local ray; do
  python examples/embodiment/tools/robodojo_matrix_adapter/fastreset_smoke.py \
    --owner "$owner" --task insert_key --output "$PRIVATE_OUTPUT/$owner"
done
```

probe 使用 hold action，适用于三步内不会自行成功的场景。它将 episode limit 设为 3，先单步执行，再手动重置 lane 0，随后提交两个 action 的 chunk。它检查真实 adapter 的 reward、termination、truncation、有效 action mask、两次 peer 审计、终止前 observation 和单 lane autoreset，并在结果中保存实际抽到的 layout index 和 simulation seed。

## 实测结果

2026-12-06 01:08:22 UTC+8，Baidu AIHC 的 Job `job-qyo9553lcmzm` 及其 Pod 均核验为 Succeeded。指定队列为 `aihcq-qwsdq6rjvse5`，单节点、1 张 NVIDIA RPBZZZ6、driver 580.159.04。Isaac Sim 5.1 镜像 digest 为 `sha256:16183f0d6350df2dc134b6e416094e9eee90a6f734e6b153911dc41fdd005868`。任务为 `insert_key`，ARX-X5、eval seed 0、layout RNG seed 0，数据版本 `7289160159f99f9a65d3dc56921b053e14676326`。开始前按清单验证了该任务 55 个 layout 文件。每条路径各运行一次。外层 Job 预算 3600 秒，每条路径设 1500 秒上限。

| 路径 | 实际抽到的 layout index，按 lane 0 / lane 1 排列 | chunk 结束 | 自动 reset 后 action 计数 | 进程退出码 | GPU 收尾采样 |
|---|---|---|---|---:|---:|
| local | 51 / 24 → 25 / 24 → 25 / 6 | lane 1 在第 2 个 action 截断 | [2, 0] | 0 | 0 MiB |
| Ray | 51 / 24 → 25 / 24 → 25 / 6 | lane 1 在第 2 个 action 截断 | [2, 0] | 0 | 0 MiB |

两条路径对应的 simulation seeds 也逐项一致。两个 lane 实际完成该 chunk 的两个 action。训练端收到的 reward 均为 0，termination 均为 false，终止前 observation 的 action 计数是 [2, 3]。手动 reset lane 0 和自动 reset lane 1 时，peer 状态与 RNG 审计均通过。两份已捕获的 driver 日志中，Kit Error/Fatal 和 Python traceback 匹配行均为 0；日志包含 Warning。0 MiB 是单卡收尾采样，CPU 后代进程没有逐 PID 验证。此次 probe 未加载 policy，不能据此评估成功率或 PPO 收敛。

GPU 实测使用 RLinf `80b70fba5b0782d45af1fff3a2721b0e6000b39d`。后续兼容修订 `58c9ac8a0e0916002c2e2611fba9b0eaf28f46d1` 保留原 adapter 已有的 seed manifest 语义和异常类型，并对显式清单缺少任务提供诊断。此修订仅改变显式提供清单的生产代码分支。两版在同一 probe 参数下分别用 CPU 构造真实 Hydra 配置和 adapter 的初始 reset ID，两个 split 的配置摘要逐字节一致，初始 reset ID 都为 [196044, 68239]。此次 GPU 任务未重跑修订版。CPU 测试共 36 项通过，包括模拟 native early success 的原始 / 自定义正奖励、执行 mask、termination 优先级、partial autoreset，以及真实 CPU Ray 错误传播。[GPU 实测提交](https://github.com/gpulost/RLinf/commit/80b70fba5b0782d45af1fff3a2721b0e6000b39d) · [兼容修订](https://github.com/gpulost/RLinf/commit/58c9ac8a0e0916002c2e2611fba9b0eaf28f46d1)

两份私有 `result.json` 的 SHA256 分别为 local `5de8f0310e8bf73b9c19a4965b7763faf6ff444d7a7fcbcce2c9e7a8ca2931ab` 和 Ray `22bf15cda59b9d87a782eeb6775f4f3ce9814b802d7dd0699b035a5433ffcb2e`。

另行复核同一 runtime 的 54 项 native 矩阵通过记录，包括 42 项 180 秒首轮通过和 12 项 900 秒补测通过。324 条双 lane step 记录含 648 条 lane 观测和 540 次实际执行的 action，54 个 episode boundary 全部为预算截断。非零奖励、自然成功、termination=true 的记录均为 0。54 个 task 在新配置下都能 compose train 和 eval，实际运行新的 RLinf GPU probe 的 task 为本页的 `insert_key`。[首轮结果](https://github.com/gpulost/dexmalharness/blob/230d89279960d5c888422ab448831f0b67ce6f7a/operations/robodojo-44d-full54-20261205/RESULTS-44D.md) · [官方输入补测](https://github.com/gpulost/dexmalharness/tree/main/operations/robodojo-official-camera900-20261205) · [条件输入补测](https://github.com/gpulost/dexmalharness/tree/main/operations/robodojo-conditional-camera900-20261205)
