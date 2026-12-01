# RoboDojo shared World：开发中

此目录基于 RLinf PR #1930 的 head `7e9e09da76c40f69cf8d121bf4f820b0a07a1f24`。`runtime.patch` 针对独立的 RoboDojo runtime 源码 `6d76a0c4a49a7a47bf5ee3924de2ccd7ecb8a8b7`，用于在 RLinf fork 中审阅和复现 runtime 变更；不要直接应用到 RLinf checkout。

当前 patch 提供 lane 级控制队列、instruction、reward 状态操作及对应测试，**尚未接入 shared-world VectorEnv，也尚未实现完整 selective reset**。现有 RLinf 默认行为保持不变，不应把此开发阶段的 patch 当作可用的训练方案。

在上述 RoboDojo runtime 基线上检查与应用 patch：

```bash
git -C /path/to/RoboDojo apply --check /path/to/RLinf/contrib/robodojo_shared_world/runtime.patch
git -C /path/to/RoboDojo apply /path/to/RLinf/contrib/robodojo_shared_world/runtime.patch
```

使用 RoboDojo 环境中的 Python 运行：

```bash
python -m pytest -q tests/test_bridge.py tests/test_control_manager.py tests/test_reward_lane_reset.py tests/test_observation_lane_reset.py
```

还需完成 candidate 初态稳定性、异步 episode、peer 物理状态、轨迹和端到端训练验证。当前版本仅供开发和审阅。
