RoboLab 训练与评测
==================

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/robolab.png
   :align: center
   :width: 90%
   :alt: RoboLab manipulation benchmark

   RoboLab (`NVlabs/RoboLab <https://github.com/NVlabs/RoboLab>`__).

RoboLab 是基于 Isaac Sim 的机器人操作 benchmark，包含 120 个任务，覆盖程序性、关系性和视觉能力，以及三个难度等级。RLinf 支持使用 OpenPI π₀.₅ policy 在 DROID joint-position 任务上开展 PPO 训练和评估。

概览
----

使用两路 RGB 观测、机器人状态和自然语言指令训练或评估 policy。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 模型
      :text-align: center

      π₀.₅ / OpenPI

   .. grid-item-card:: 算法
      :text-align: center

      PPO 与评估

   .. grid-item-card:: 任务
      :text-align: center

      120 个操作任务

   .. grid-item-card:: 硬件
      :text-align: center

      NVIDIA GPU / Isaac Sim

任务
~~~~

.. list-table::
   :header-rows: 1

   * - 分类
     - 内容
   * - Difficulty
     - simple / moderate / complex
   * - Procedural
     - affordance / reorientation / stacking
   * - Relational
     - conjunction / counting / spatial
   * - Visual
     - color / semantics / size

任务元数据包含名称、指令、难度、能力属性、时长和源码路径。按照 :doc:`评估指南 <../../evaluations/guides/robolab>` 中的导出命令查询当前安装版本的全部任务。

观测与动作
~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - 字段
     - 格式
   * - Observation
     - 两路 224×224 RGB 图像；7 维关节位置与 1 维夹爪状态。
   * - Action
     - 8 维动作：7 维关节位置目标与 1 维夹爪目标，动作块长度为 15。
   * - Reward
     - 成功回合的终止奖励为 1，其余为 0。
   * - Prompt
     - 任务元数据中的自然语言指令。

安装与运行
----------

.. include:: _setup_common.rst

.. tab-set::

   .. tab-item:: OpenPI π₀.₅

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         bash requirements/install.sh embodied --model openpi --env robolab && source .venv/bin/activate

      **2. 下载模型**

      下载面向 RoboLab DROID 关节位置任务的 PyTorch 转换权重：

      .. code-block:: bash

         hf download RLinf/RLinf-Pi05-RoboLab-droid-jointpos --local-dir ./RLinf-Pi05-RoboLab-droid-jointpos

      **3. 启动训练或评测**

      .. list-table::
         :header-rows: 1
         :widths: 24 46 30

         * - 配方
           - 配置
           - 命令后缀
         * - OpenPI π₀.₅（PPO）
           - ``examples/embodiment/config/robolab_banana_in_bowl_ppo_openpi_pi05.yaml``
           - ``robolab_banana_in_bowl_ppo_openpi_pi05``
         * - OpenPI π₀.₅（评测）
           - ``evaluations/robolab/robolab_pi05_droid_jointpos.yaml``
           - ``robolab_pi05_droid_jointpos``

      在 ``BananaInBowlTask`` 上启动 PPO 训练（启用按环境自动重置）：

      .. code-block:: bash

         bash examples/embodiment/run_embodiment.sh \
           robolab_banana_in_bowl_ppo_openpi_pi05 \
           actor.model.model_path=./RLinf-Pi05-RoboLab-droid-jointpos

      单个 env worker 可以让两个 stage 各推理 4 个环境，合用一个 Isaac Sim 实例运行 8 个环境。在 PPO 配方中设置以下字段。

      .. code-block:: yaml

         rollout:
           pipeline_stage_num: 2
         env:
           train:
             total_num_envs: 8
             share_world_across_stages: true

      默认每个 stage 启动一个 Isaac Sim 实例。开启共享后，worker 收齐两个 stage 的动作，再推进全部 8 个环境，并向每个 stage 返回各自的 4 条结果。每个环境独立计算奖励、记录终止观测并重置。World 数量改变会影响初始状态的采样顺序，同一 seed 也可能得到不同的轨迹。评测时可单独开启 ``env.eval.share_world_across_stages`` 。多个 RoboLab worker 启用共享时，各自在输出目录的 ``world-<rank>/`` 子目录中保存原生录制文件。

      如果使用 8 张 GPU 只跑训练，每卡运行一个有 16 个 lane 的 World，可以在同一份配方中设置以下字段。128 是所有 env worker 的环境总数，每卡上的 rollout worker 分两批推理，每批 8 个 lane。

      .. code-block:: yaml

         cluster:
           component_placement:
             actor,env,rollout: 0-7
         runner:
           val_check_interval: -1
         rollout:
           pipeline_stage_num: 2
         env:
           train:
             total_num_envs: 128
             share_world_across_stages: true
         actor:
           global_batch_size: 128

      比较相同策略决策数下的 rollout 用时，要保持每个 episode 的步数上限和 action chunk 长度一致。这个配方每个 chunk 有 15 个动作，每个 lane 每轮运行 300 步，因此 128 个 lane 各请求 20 个 chunk。做 64 个 lane 的对照时，将 ``env.train.total_num_envs`` 设为 64，将 ``env.train.max_steps_per_rollout_epoch`` 设为 600。两组每轮都请求 2,560 次策略决策。

      或运行默认任务的独立评测（``BowlStackingLeftOnRightTask``，10 个回合）：

      .. code-block:: bash

         bash evaluations/run_eval.sh robolab robolab_pi05_droid_jointpos \
           rollout.model.model_path=./RLinf-Pi05-RoboLab-droid-jointpos

      日志与 TensorBoard 事件写入 ``logs/<timestamp>-<config_name>/`` 。

导出全部 120 个任务、配置任务步数上限以及运行完整 benchmark 的步骤见 :doc:`评估指南 <../../evaluations/guides/robolab>` 。

.. warning::

   保持 ``env.train.enable_offload: false`` 。RoboLab 不支持在 rollout 与训练之间挂起并恢复运行中的 Isaac Sim 环境。

可视化与结果
------------

PPO 训练期间在终端或 TensorBoard（``tensorboard --logdir ./logs --port 6006``\ ）中查看 ``env/success_once`` 和 ``env/return`` ，验证与评估期间查看 ``eval/success_once`` 和 ``eval/score`` 。训练指标定义见 :doc:`训练指标 <../../reference/metrics>` 。下面列出同一组 120 个任务、每任务 10 回合的基准评估结果；评估指标与日志说明见 :doc:`评估指南 <../../evaluations/guides/robolab>` 。


.. list-table::
   :header-rows: 1

   * - 评测
     - 成功率
     - 归一化得分
   * - RoboLab paper π₀.₅
     - 28.00%
     - 0.4300
   * - Native RoboLab + JAX
     - 27.83%
     - 0.4198
   * - Native RoboLab + Torch (compiled)
     - 26.50%
     - 0.4134
   * - RLinf + Torch (aligned, eager)
     - 27.00%
     - 0.4228
