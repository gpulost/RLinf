# RoboDojo shared World：开发中

RLinf 分支基于 PR #1930 的 head `7e9e09da76c40f69cf8d121bf4f820b0a07a1f24`。`runtime.patch` 的应用目标为独立 RoboDojo runtime 基线 `6d76a0c4a49a7a47bf5ee3924de2ccd7ecb8a8b7`。应用后的源码对应 [gpulost/RoboDojo 的 78e7450](https://github.com/gpulost/RoboDojo/commit/78e7450e745dc0d5e65a3ea2da31e5185ab9e405)。

在同一个 rollout stage 下运行多个 World 时，把 `rollout.pipeline_stage_num` 设为 1，并将 `env.train.task_config.shared_world` 设为 true。`env.train.task_config.shared_world_lanes_per_world` 指定每个 World 的 lane 数，必须整除每个 rank 的本地环境数。例如 8 卡 128 个训练环境、每个 World 4 个 lane，即每卡 1 个 stage 管理 4 个 World。每个 World 拥有独立的 Isaac 进程，`RoboDojoProcess.world_topology()` 从各进程查询实际 PID 和 lane 数。多个 World 并行推进，返回值按全局 lane 顺序排列。分组和故障清理已通过 CPU 测试，包括 spawn 子进程的并行推进与取消。 若同一 rank 的多个 World 同时 reset，可用 `shared_world_reset_concurrency=1` 把该 rank 的 reset 分批串行执行。环境 step 仍在不同 World 间并行。

该开发快照已实现 opt-in shared World、同步多 lane step 和使用独立 candidate 准备初态的 selective reset。当前只针对 Put Bottles Into Dustbin、ARX-X5、CPU PhysX 路径进行探索。shared World 的 GPU 绑定依赖 Linux Landlock、NVIDIA 标准设备节点和 Vulkan ICD；已在本任务 AIHC Job 的单卡双 Ray stage 验证。4 lane 和双 stage 环境侧 smoke 已运行；reset 修复后，4 lane public API 的 cold reset、partial reset 和 terminal latch 已再次通过；固定瓶型 pool 和 pre-play collision groups 的 4 lane 物理测试覆盖了跨 lane 落瓶、两次 partial reset 的抓持 peer 轨迹，以及全部 10 瓶型；这些是受控验证，不能代替完整 policy 轨迹。isolated/shared 相机 RGB 像素对照未通过，包含模型的 8 卡端到端 PPO 尚未验证。提前终止 action chunk 的 PPO mask 已通过 CPU 回归，分布式训练仍待验证。**不要将该快照用于正式训练。** RLinf 的默认路径保持原有行为。

在 RoboDojo runtime 基线上检查与应用 patch：

```bash
git -C /path/to/RoboDojo apply --check /path/to/RLinf/contrib/robodojo_shared_world/runtime.patch
git -C /path/to/RoboDojo apply /path/to/RLinf/contrib/robodojo_shared_world/runtime.patch
```

使用 RoboDojo 环境中的 Python 运行 `python -m pytest -q`。环境侧验证不能代替相机、接触、success 和完整 PPO 验证。

**`shared_world_camera_mode: per_camera` 当前已由 public VectorEnv 拒绝。** 固定 pool 与 per-camera 同时启用时，warm reset 后的物体位置会在后续物理 tick 被写回；跨 lane 注入测试因注入位置被覆盖而无法判定过滤是否有效。cold reset 可通过，普通 public API smoke 无法发现此问题。isolated/shared 的 RGB 对照也尚未达到门槛。默认 `tiled` 模式不触发上述已观测的 per-camera 回归。

Candidate camera readiness 超时后至多重建一次，并只在正常回收后继续；random reset 在成功应用前不会提交 lane RNG。此最终版本通过 CPU 回归和 GPU0 上的一次重建、random 两次耗尽及 cleanup 故障测试；真实八卡训练仍待验证。

Random reset 在 candidate 物理稳定性检查失败时，仅重采失败 lane；布局有界且共享 deadline，camera 超时重建保持同一输入。固定 seed 模式不在 runtime 内改 seed。该策略经过 CPU 及一组受控 GPU 注入验证，真实八卡训练仍待验证。
