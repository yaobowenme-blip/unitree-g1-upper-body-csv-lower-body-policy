# Unitree G1 上肢 CSV · 下肢 Policy · 上下肢解耦 (`unitree_rl_mjlab_lower-locomotion`)

本项目基于 [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) 与 [mjlab](https://github.com/mujocolab/mjlab) 二次开发，面向 **Unitree G1（29-DoF）** 人形机器人，实现**下肢（12-DoF）及下肢+腰部（15-DoF）强化学习步态控制**与**上肢 14-DoF 交警手势 CSV 轨迹播放**的上下肢解耦训练、仿真验证、C++ 实机部署及高频遥测诊断。

> Upper-body CSV playback and lower-body (+ waist) RL policy for decoupled upper/lower-body control on Unitree G1, trained in MjLab and deployed via ONNX Runtime.

**快速入口**：
- [版本记录](VERSIONS.md)：覆盖 `v1-arms-level` 至 `v6-five-gestures` 六个阶段快照（上肢水平 → 上肢下垂 → CSV 部署 → 联动组件 → 四动作 → 五动作）。
- [五动作部署配置](deploy/robots/g1_loco_traffic_waist/config/config.yaml)：引用 5 套 [交警手势 CSV](deploy/robots/g1_loco_traffic_waist/config/gesture_csv) 与部署 ONNX 策略。
- [五动作训练记录](artifacts/g1-traffic-waist-five/)：归档最终 `.pt` 权重与 `env.yaml` / `agent.yaml` 训练参数。

核心工作流：

`手势轨迹生成 (CSV)` → `三状态解耦训练 (mjlab / rsl_rl)` → `键盘仿真验证 (MuJoCo)` → `ONNX 导出` → `Sim2Sim / 实机部署 (C++)` → `分段日志与高频抖动分析`

<div align="center">
  <img src="doc/gif/g1-loco-traffic-waist-real.gif" width="280" alt="Unitree G1 实机部署：下肢行走与 5 套交警手势"/>
  <br/>
  <sub>Unitree G1 实机部署演示（<code>g1_loco_traffic_waist</code>：15-DoF 下肢+腰部策略行走与 5 套上肢交警手势，2× 加速剪辑）</sub>
</div>

---

## 1. 核心特性与任务演进

### 1.1 自定义任务总览

本项目在 `src/tasks/velocity/config/` 下扩展了 4 组 G1 下肢解耦任务（按演进顺序排列，当前主力为 `g1_loco_traffic_waist`）：

| 任务族 | 注册 Task ID（Flat / Rough） | 策略控制 DoF | Actor 观测维数 | 上肢控制方式 | 动作滤波 | 对应部署目录 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **g1_12dof** | `Unitree-G1-12Dof-Flat`<br>`Unitree-G1-12Dof-Rough` | 12-DoF（双腿） | 81 | 上肢与腰部锁定在默认姿态 | 无 | `deploy/robots/g1_loco` |
| **g1_12dof_traffic** | `Unitree-G1-12Dof-Traffic-Flat`<br>`Unitree-G1-12Dof-Traffic-Rough` | 12-DoF（双腿） | 81 | `play_arm_motion_from_csv` 随机播放上肢手势 CSV | 无 | `deploy/robots/g1_loco` |
| **g1_loco_traffic** | `Unitree-G1-LOCO-Traffic-Flat`<br>`Unitree-G1-LOCO-Traffic-Rough` | 12-DoF（双腿，腰部高刚度 PD 锁定） | 81 | `TrafficLocoController` 三状态互斥控制（手势播放仅驱动 14-DoF 双臂） | `EmaJointPositionAction`（支持 `action_ema_alpha`） | `deploy/robots/g1_loco_traffic` |
| **g1_loco_traffic_waist**（推荐主力） | `Unitree-G1-LOCO-Traffic-Waist-Flat`<br>`Unitree-G1-LOCO-Traffic-Waist-Rough` | **15-DoF（双腿 12 + 腰部 3）** | 84 | `TrafficLocoController` 三状态互斥控制，内置 5 套交警手势随机采样 | 原始策略输出（部署端支持 `deploy.yaml` 热开关 EMA） | `deploy/robots/g1_loco_traffic_waist` |

### 1.2 三状态解耦训练模式（`TrafficLocoController`）

在 `g1_loco_traffic` 与 `g1_loco_traffic_waist` 中，每个环境在 `reset` 时按预设概率互斥进入以下三种模式之一（源码见 `src/tasks/velocity/mdp/traffic_loco_events.py`）：

1. **`locomotion`（默认概率 40%）**：下发非零速度指令（`‖cmd‖ ≥ 0.1`），双臂保持默认姿态，训练全向行走与转向能力。
2. **`stand_default`（默认概率 10%）**：速度指令清零，双臂保持默认姿态，训练稳定站立。
3. **`traffic_gesture`（默认概率 50%）**：速度指令清零，双臂按 50 Hz（`motion_dt=0.02s`）播放交警指挥手势 CSV 轨迹，下肢（及腰部）自主抗扰维持平衡。

### 1.3 策略观测与动作规格（50 Hz，`step_dt = 0.02s`）

- **Actor 观测**：`base_ang_vel (3)` + `projected_gravity (3)` + `velocity_commands (3)` + `gait_phase (2, period=0.6s)` + `joint_pos_rel (29)` + `joint_vel_rel (29)` + `last_action (12 或 15)`，共计 **81 维（12-DoF）** 或 **84 维（15-DoF）**。
- **策略动作**：
  - `g1_loco_traffic`：左腿 6 + 右腿 6（电机 ID `0..11`）。
  - `g1_loco_traffic_waist`：左腿 6 + 右腿 6 + 腰部 yaw/roll/pitch 3（电机 ID `0..14`），采用 G1 公式 PD 参数并与部署侧 `deploy.yaml` 对齐。
- **上肢控制**：左右臂 14-DoF（电机 ID `15..28`）由外部 CSV 轨迹播放器独立控制，不纳入 RL 动作空间。

---

## 2. 仓库目录结构

```text
unitree_rl_mjlab_lower-locomotion/
├── doc/                                   # 环境安装文档（setup_zh.md / setup_en.md）
├── src/
│   ├── assets/robots/unitree_g1/          # G1 12-DoF / loco_traffic / loco_traffic_waist 机器人常量与 XML
│   └── tasks/velocity/
│       ├── config/
│       │   ├── g1_12dof/                  # 纯 12-DoF 下肢速度跟踪任务
│       │   ├── g1_12dof_traffic/          # 12-DoF 下肢 + 早期手臂 CSV 播放任务
│       │   ├── g1_loco_traffic/           # 12-DoF 下肢 + 三状态 TrafficLoco + Action EMA 任务
│       │   └── g1_loco_traffic_waist/     # 15-DoF（腿+腰）+ 三状态 5 动作任务（当前主力）
│       └── mdp/
│           ├── actions.py                 # EmaJointPositionActionCfg（与部署端对齐）
│           ├── arm_motion_events.py       # 14/17 列手臂 CSV 加载与回放
│           ├── traffic_loco_events.py     # 三状态 TrafficLocoController 与模式统计指标
│           ├── events.py                  # reset 时上肢目标保持等事件
│           └── rewards.py                 # 定制化站立/速度/姿态奖励项
├── scripts/
│   ├── train.py                           # RL 训练入口（自动记录 motion_id 采样日志）
│   ├── play.py                            # 标准 MuJoCo 策略回放
│   ├── play_keyboard.py                   # 键盘交互遥控回放（依赖 keyboard_teleop.py）
│   ├── export_pt_to_onnx.py               # 批量或指定 checkpoint 将 .pt 导出为 .onnx
│   ├── eval_stand_vel.py                  # 站立/手势阶段下肢关节速度统计评测
│   ├── plot_segment_body_log.py           # pelvis→waist→torso 姿态链与分段日志绘图
│   ├── checkpoint_policy_hf_summary.py    # 跨 checkpoint 50Hz 策略动作与 15-25Hz 高频抖动汇总
│   ├── plot_deploy_log.py                 # 部署 track.csv 手臂跟踪曲线绘图
│   └── traffic_gesture/                   # 5 套交警手势 CSV 生成脚本与 MuJoCo 独立预览工具
├── simulate/                              # 集成的 unitree_mujoco 仿真器（Sim2Sim）
└── deploy/
    ├── include/                           # 扩展后的 isaaclab C++ 推理框架（支持 Action EMA 等）
    └── robots/
        ├── g1_loco/                       # g1_ctrl_loco（早期 12-DoF + Traffic 控制器）
        ├── g1_loco_traffic/               # g1_ctrl_loco_traffic（12-DoF 三状态 + 分段日志）
        └── g1_loco_traffic_waist/         # g1_ctrl_loco_traffic_waist（15-DoF 主力部署控制器）
```

---

## 3. 环境安装与依赖

### 3.1 Python 训练与分析环境

详细安装步骤参考 [doc/setup_zh.md](doc/setup_zh.md)（英文版见 [doc/setup_en.md](doc/setup_en.md)）。核心依赖定义在 `setup.py`：

- `mjlab==1.2.0`、`mujoco==3.5.0`、`mujoco-warp==3.5.0`、`warp-lang==1.12.0`
- 推荐环境：Ubuntu 22.04 + NVIDIA GPU（驱动 >= 550）+ Python 3.11（Conda）

```bash
conda create -n unitree_rl_mjlab python=3.11
conda activate unitree_rl_mjlab

pip install scipy
pip install -e .
```

### 3.2 C++ 仿真与实机部署依赖

```bash
# 基础编译与渲染依赖
sudo apt update
sudo apt install -y libyaml-cpp-dev libboost-all-dev libeigen3-dev libspdlog-dev libfmt-dev libglfw3-dev

# 安装 cyclonedds
cd ~
git clone https://github.com/eclipse-cyclonedds/cyclonedds.git
cd cyclonedds && mkdir -p build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local
sudo make install

# 安装 unitree_sdk2
cd ~
git clone https://github.com/unitreerobotics/unitree_sdk2.git
cd unitree_sdk2 && mkdir -p build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/opt/unitree_robotics
sudo make install
```

---

## 4. 使用指南

### 4.1 生成与预览交警手势轨迹（CSV）

`scripts/traffic_gesture/` 提供 5 套基于五次（minimum-jerk）关节空间插值（含右臂水平圆弧笛卡尔 IK 工具 `horizontal_arc.py`）的 50 Hz 手势生成脚本，输出为 **14 列无表头弧度制 CSV**（左臂 7 关节 + 右臂 7 关节），可直接被训练 `TrafficLocoController` 与 C++ 部署 `ArmMotionPlayer` 加载：

| 脚本 | 默认对应手势 CSV（`deploy/robots/g1_loco_traffic_waist/config/gesture_csv/`） | 动作说明 |
| :--- | :--- | :--- |
| `create_gesture1.py` | `gesture1_stop_auto.csv` | 停止手势 |
| `create_gesture2.py` | `gesture2_forward_auto.csv` | 右方直行手势 |
| `create_gesture3.py` | `gesture3_left_wave_auto.csv` | 左转/左侧摆臂手势 |
| `create_gesture4.py` | `gesture4_left_wave_auto.csv` | 左侧循环摆臂手势 |
| `create_gesture5.py` | `gesture5_right_wave_auto.csv` | 右侧摆臂手势（gesture3 左右镜像） |

单独在 MuJoCo 中预览任意手势 CSV（无需加载 RL 策略）：

```bash
python scripts/traffic_gesture/visualize_gesture.py \
  --csv deploy/robots/g1_loco_traffic_waist/config/gesture_csv/gesture1_stop_auto.csv \
  --loop --speed 1.0 --plot-arms
```

### 4.2 强化学习训练

训练主力 15-DoF（下肢 + 腰部）五动作解耦策略：

```bash
python scripts/train.py Unitree-G1-LOCO-Traffic-Waist-Flat --env.scene.num-envs=4096
```

其他常用训练与断点续训命令：

```bash
# 12-DoF 下肢 + 三状态交警手势（带 Action EMA）
python scripts/train.py Unitree-G1-LOCO-Traffic-Flat --env.scene.num-envs=4096

# 12-DoF 基础下肢速度跟踪
python scripts/train.py Unitree-G1-12Dof-Flat --env.scene.num-envs=4096

# 12-DoF 下肢 + 早期手臂 CSV 播放
python scripts/train.py Unitree-G1-12Dof-Traffic-Flat --env.scene.num-envs=4096

# 多 GPU 训练
python scripts/train.py Unitree-G1-LOCO-Traffic-Waist-Flat \
  --gpu-ids 0 1 \
  --env.scene.num-envs=4096

# 断点续训示例
python scripts/train.py Unitree-G1-LOCO-Traffic-Waist-Flat \
  --env.scene.num-envs=4096 \
  --agent.resume True \
  --agent.load-run <run_dir_name> \
  --agent.load-checkpoint model_10000.pt \
  --agent.max-iterations 30000
```

- 查看全部已注册环境：`python scripts/list_envs.py`
- 训练权重与日志默认保存在 `logs/rsl_rl/<experiment_name>/<date_time>/`：
  - `g1_loco_traffic_waist_velocity`
  - `g1_loco_traffic_velocity`
  - `g1_12dof_traffic_velocity`
  - `g1_12dof_velocity`
- 训练过程中会自动记录 `TrafficLocoController` 的手势采样日志，并在保存 checkpoint 时同步导出 ONNX。

### 4.3 仿真验证与键盘遥控（Play）

标准回放（`play=True` 模式下 `g1_loco_traffic*` 默认将 `traffic_gesture_prob` 置为 `1.0` 以直接检验手势平衡）：

```bash
python scripts/play.py Unitree-G1-LOCO-Traffic-Waist-Flat \
  --checkpoint_file=logs/rsl_rl/g1_loco_traffic_waist_velocity/<date_time>/model_30000.pt
```

键盘交互遥控回放（`scripts/play_keyboard.py`）：

```bash
python scripts/play_keyboard.py Unitree-G1-LOCO-Traffic-Waist-Flat \
  --checkpoint_file=logs/rsl_rl/g1_loco_traffic_waist_velocity/<date_time>/model_30000.pt
```

键盘遥控按键（见 `scripts/keyboard_teleop.py`）：

| 按键 | 功能 |
| :--- | :--- |
| `↑` / `↓` | 前进 / 后退线速度指令 |
| `←` / `→` | 左转 / 右转角速度指令 |
| `Z` | 速度指令清零（原地站立） |

### 4.4 批量导出 ONNX 策略

如需从历史 `.pt` 权重补导部署用 `.onnx` 文件（输出到同目录同名 `.onnx`）：

```bash
# 导出指定目录下全部 model_*.pt
python scripts/export_pt_to_onnx.py Unitree-G1-LOCO-Traffic-Waist-Flat \
  --pt-dir logs/rsl_rl/g1_loco_traffic_waist_velocity/<date_time>

# 仅导出指定若干 checkpoint
python scripts/export_pt_to_onnx.py Unitree-G1-LOCO-Traffic-Waist-Flat \
  --pt-dir logs/rsl_rl/g1_loco_traffic_waist_velocity/<date_time> \
  --pts model_10000,model_20000,model_30000
```

---

## 5. Sim2Sim 与实机部署（C++）

### 5.1 配置策略与手势文件

以主力控制器 `deploy/robots/g1_loco_traffic_waist/` 为例：

1. 将导出的 ONNX 文件放入 `deploy/robots/g1_loco_traffic_waist/config/policy/loco_traffic_waist/v0/exported/`。
2. 在 `deploy/robots/g1_loco_traffic_waist/config/config.yaml` 中配置：
   - `FSM.Velocity.policy_onnx` 与 `FSM.LocoTraffic.policy_onnx`：指向目标 `.onnx` 文件（支持两状态独立配置不同策略）。
   - `FSM.LocoTraffic.motion_files` 与 `FSM.ArmPreview.motion_files`：待播放的手势 CSV 列表。
   - `Logging`：按需开关分段日志、腰部/骨盆/躯干/腿部高频日志。
3. 在 `deploy/robots/g1_loco_traffic_waist/config/policy/loco_traffic_waist/v0/params/deploy.yaml` 中核对 PD 刚度/阻尼、关节 `scale`/`offset`，以及免重编热开关参数 `action_ema_enable` / `action_ema_alpha`。

### 5.2 编译控制器与仿真器

```bash
# 1. 编译主力控制器 g1_ctrl_loco_traffic_waist（15-DoF）
cd deploy/robots/g1_loco_traffic_waist
mkdir -p build && cd build
cmake .. && make -j$(nproc)

# （可选）编译 12-DoF 三状态控制器 g1_ctrl_loco_traffic
cd deploy/robots/g1_loco_traffic
mkdir -p build && cd build
cmake .. && make -j$(nproc)

# （可选）编译早期 12-DoF 控制器 g1_ctrl_loco
cd deploy/robots/g1_loco
mkdir -p build && cd build
cmake .. && make -j$(nproc)

# 2. 编译 Sim2Sim 仿真器 unitree_mujoco
cd simulate
mkdir -p build && cd build
cmake .. && make -j$(nproc)
```

> 注：`simulate/config.yaml` 当前默认开启 `enable_elastic_band: 1`（虚拟吊绳），可在 Sim2Sim 中辅助上电起立或测试抗扰。

### 5.3 Sim2Sim 仿真部署

终端 1 启动仿真器（需连接手柄）：

```bash
./simulate/build/unitree_mujoco
```

终端 2 启动对应控制器（`--network lo`）：

```bash
# 主力 15-DoF（腿+腰）+ 交警手势
cd deploy/robots/g1_loco_traffic_waist/build
./g1_ctrl_loco_traffic_waist --network lo

# 12-DoF + 交警手势
cd deploy/robots/g1_loco_traffic/build
./g1_ctrl_loco_traffic --network lo

# 早期 12-DoF 控制器
cd deploy/robots/g1_loco/build
./g1_ctrl_loco --network=lo
```

### 5.4 实机部署流程

1. **吊装上电**：将 G1 机器人吊装并上电，等待进入 `零力矩模式`。
2. **进入调试模式**：在 `零力矩模式` 下按遥控器 `L2 + R2`，机器人进入关节阻尼 `调试模式`。
3. **网络连接**：网线连接主机与机器人，配置主机静态 IP 为 `192.168.123.222`、子网掩码 `255.255.255.0`，并通过 `ifconfig` 确认网卡名（如 `enp5s0`）。
4. **启动实机控制程序**：

```bash
cd deploy/robots/g1_loco_traffic_waist/build
./g1_ctrl_loco_traffic_waist --network enp5s0
```

### 5.5 状态机与手柄/键盘操作说明（`g1_loco_traffic_waist` / `g1_loco_traffic`）

控制器内置 5 个 FSM 状态：`Passive`、`FixStand`、`Velocity`、`LocoTraffic`、`ArmPreview`，并在姿态异常（`bad_orientation`）时自动保护回退到 `Passive`。

| 当前状态 | 按键组合 | 目标状态 / 动作 |
| :--- | :--- | :--- |
| `Passive` | `LT + Up`（终端提示 `L2 + Up`） | 进入 `FixStand`（2s 插值起立） |
| `FixStand` | `RT + A` | 进入 `Velocity`（纯速度跟踪策略） |
| `FixStand` | `RB + X` | 进入 `LocoTraffic`（行走 + 上肢交警手势模式） |
| `FixStand` | `RB + Y` | 进入 `ArmPreview`（固定站立下仅预览双臂手势，无需策略） |
| `FixStand` / `Velocity` / `LocoTraffic` / `ArmPreview` | `LT + B` | 紧急回退至 `Passive`（低刚度阻尼保护） |
| `Velocity` / `LocoTraffic` / `ArmPreview` | `RT + A` | 返回 `FixStand` |
| `LocoTraffic` / `ArmPreview` | `RB + Right` 或键盘 `n` | 切换并播放下一个手势 CSV |
| `LocoTraffic` / `ArmPreview` | `RB + Left` 或键盘 `p` | 切换并播放上一个手势 CSV |
| `LocoTraffic` / `ArmPreview` | `RB + A` 或键盘 `r` | 重播当前手势 CSV |

---

## 6. 评估与部署日志诊断工具链

部署器在 `Logging.enabled: true` 时会将每次运行的元数据、分段手势/站立/行走数据、50 Hz 策略输出与 1 kHz 电机状态写入 `deploy/robots/<target>/logs/<State>_<timestamp>_<policy_tag>/`，可配合 `scripts/` 下工具进行定量复盘：

1. **站立/手势阶段关节速度离线评测（仿真内）**：
   ```bash
   python scripts/eval_stand_vel.py Unitree-G1-LOCO-Traffic-Flat \
     --checkpoint-file logs/rsl_rl/g1_loco_traffic_velocity/<date_time>/model_30000.pt
   ```
2. **分段身体姿态链分析（`pelvis → waist → torso`）**：
   ```bash
   python scripts/plot_segment_body_log.py \
     --session deploy/robots/g1_loco_traffic_waist/logs/<session_dir> \
     --kind gesture
   ```
3. **跨 Checkpoint 策略高频抖动汇总（50 Hz 实际动作 + 15–25 Hz 频段能量）**：
   ```bash
   python scripts/checkpoint_policy_hf_summary.py \
     --sessions-root deploy/robots/g1_loco_traffic_waist/logs \
     --glob 'LocoTraffic_*_policy_*' \
     --output-dir /tmp/ckpt_compare
   ```
4. **单次部署 `track.csv` 手臂跟踪曲线绘图**：
   ```bash
   python scripts/plot_deploy_log.py --csv <path/to/track.csv> --output /tmp/arm_track.png
   ```

---

## 7. 致谢

本项目基于以下开源项目构建：

- [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)
- [mjlab](https://github.com/mujocolab/mjlab)
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl)
- [mujoco](https://github.com/google-deepmind/mujoco) / [mujoco_warp](https://github.com/google-deepmind/mujoco_warp)
- [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) / [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2)
