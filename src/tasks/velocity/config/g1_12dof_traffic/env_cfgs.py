from src.assets.robots import(
    G1_LEG_ACTION_SCALE,
    G1_LEG_ACTUATOR_EXPR,
    get_g1_29dof_leg_robot_cfg,
)

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from src.tasks.velocity.mdp import hold_joint_pos_targets_to_default
from mjlab.managers.scene_entity_config import SceneEntityCfg

from pathlib import Path
from src.tasks.velocity.mdp.arm_motion_events import play_arm_motion_from_csv


# 粗糙地面
def unitree_g1_12dof_traffic_rough_env_cfg(play:bool = False)->ManagerBasedRlEnvCfg:
    cfg = make_velocity_env_cfg()  # 通用 velocity 环境模板

    # CCD 迭代次数提到 500，粗糙地形接触更稳
    cfg.sim.mujoco.ccd_iterations = 500

    # 接触传感器最大匹配数
    cfg.sim.contact_sensor_maxmatch = 500

    # 每步最大接触约束数
    cfg.sim.nconmax = 48

    cfg.sim.njmax = 1000  # 默认是1500, 电脑会崩；如果再低，不降低num-envs 还是会崩

    # 场景实体设为 G1
    cfg.scene.entities = {"robot": get_g1_29dof_leg_robot_cfg()}

    # 把地形射线扫描 terrain_scan 的挂载点改到 pelvis
    # 遍历 
        # 场景里已有传感器 make_velocity_env_cfg() 里已经加了 terrain_scan；
        # 没有传感器时用空元组，避免报错
    for sensor in cfg.scene.sensors or ():
        if sensor.name == "terrain_scan":
            assert isinstance(sensor, RayCastSensorCfg)
            sensor.frame.name = "pelvis"
    
    # 挂在 左右脚上 site的名字，是参考点，用来算 高度、离地、滑移等
    site_names = ("left_foot", "right_foot")

    # 脚碰撞几何体名字， 后面摩擦力/地面约束用
    # 左右脚碰撞 geom 名（每只脚 1–7），摩擦随机化用
    geom_names = tuple(
        f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
    )

    # 脚–地面接触传感器：检测踝关节子树 vs terrain，记力、腾空时间
    feet_ground_cfg = ContactSensorCfg(

        # 传感器名字。后面观测/奖励用这个名字引用
        name = "feet_ground_contact",

        # 接触的一侧（机器人）：匹配哪些几何体/刚体参与检测
        primary = ContactMatch(
            mode = "subtree",  # 匹配粒度：subtree=该 body 及其子树；
            # 踝关节正则
            pattern = r"^(left_ankle_roll_link|right_ankle_roll_link)$",
            entity="robot",   # 在哪个场景实体里找；
        ),

        # 接触的另一侧（地面）：只关心和地形的碰撞，不关心自碰
        # 没有 entity: 按 MuJoCo 全局名找 terrain
        secondary = ContactMatch(
            mode="body",  # 匹配粒度：整个 body
            pattern="terrain"  # 
        ),

        # 输出哪些量：found=有没有接触；force=接触力（3D）
        fields = ("found", "force"),

        # 多个接触点怎么合并：把所有接触力求和成一个合力（世界系）
        reduce = "netforce",

        # 每个 primary 保留几个接触结果；这里只留 1 个（净合力）
        num_slots = 1,

        # 额外跟踪腾空/着地时间（current_air_time 等），给步态奖励用
        track_air_time = True,

    )

    # 自碰撞传感器： pelvis 子树内部碰撞，保留 4 帧历史
    # subtree 是看 pelvis 下面整棵连杆树
    self_collision_cfg = ContactSensorCfg(
        name= "self_collision",
        primary = ContactMatch(
            mode="subtree",
            pattern="pelvis",
            entity="robot"
        ),
        secondary = ContactMatch(
            mode="subtree",
            pattern="pelvis",
            entity="robot"
        ),
        fields=("found", "force"), # 输出： 是否接触，接触力
        reduce="none",  # 不要合力
        num_slots=1,  # 快速、非确定性取 num_slots 个接触
        history_length=4,
    )
    
    # 为了个float 兼容，去掉 高度扫描传感器
    cfg.scene.sensors = tuple(
        s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
    )

    # 将上面两个传感器添加到场景传感器列表
    cfg.scene.sensors = (cfg.scene.sensors or ())+ (feet_ground_cfg, self_collision_cfg)

    # 如果地形生成器存在，启用 curriculum 学习
    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = True


    # 关节位置缩放
    joint_pos_action =  cfg.actions["joint_pos"]
    # 断言 joint_pos_action的类型是不是 JointPositionActionCfg
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    # 只控制腿部 12dof
    joint_pos_action.actuator_names=G1_LEG_ACTUATOR_EXPR
    joint_pos_action.scale = G1_LEG_ACTION_SCALE

    # 设置reset的时候，上肢的默认角度
    cfg.events["hold_default_joint_targets"] = EventTermCfg(
        func=hold_joint_pos_targets_to_default,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # 仓库根目录：.../unitree_rl_mjlab_lower-locomotion
    _REPO_ROOT = Path(__file__).resolve().parents[5]
    _MOTION_DIR = _REPO_ROOT / "deploy/robots/g1_loco/config"

    _TRAFFIC_ARM_MOTION_FILES = [
        str(_MOTION_DIR / "gesture_csv/gesture1_stop_20260826.csv"),
        # str(_MOTION_DIR / "motions/gesture1_stop_seg000_f0057_f0147_pad30_core0087-0117.csv"),
        # str(_MOTION_DIR / "motions/gesture2_forward_seg000_f0157_f0272_pad30_core0187-0242.csv"),
        # str(_MOTION_DIR / "motions/gesture3_left_turn_seg000_f0280_f0410_pad30_core0310-0380.csv"),
        # str(_MOTION_DIR / "motions/gesture4_left_turn_waiting_seg000_f0407_f0516_pad30_core0437-0486.csv"),
        # str(_MOTION_DIR / "motions/gesture5_right_turn_seg000_f0542_f0676_pad30_core0572-0646.csv"),
        # str(_MOTION_DIR / "motions_2/gesture6_lane_changing_seg000_f0693_f0781_padL10R10_core0703-0771.csv"),
        # str(_MOTION_DIR / "motions/gesture7_slow_down_seg000_f0786_f0901_pad30_core0816-0871.csv"),
        # str(_MOTION_DIR / "motions/gesture8_pull_over_seg000_f0930_f1051_pad30_core0960-1021.csv"),
    ]

    cfg.events["play_arm_csv"] = EventTermCfg(
        func=play_arm_motion_from_csv,
        mode="step",
        params={
            "motion_files": _TRAFFIC_ARM_MOTION_FILES,
            "motion_dt": 0.0666667,   # 与 deploy TrafficLoco 一致
            "play_prob": 0.5,         # 一半 episode 播臂，一半保持默认姿
            "random_start": True,     # True=随机相位；False=从头播
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # view 或者play 时，相机跟这 torso_link走，这样就能一直看到robot
    cfg.viewer.body_name = "torso_link"

    # 将速度指令箭头抬高1.15m（相对于robot 根 link 1.15m），方便看
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.viz.z_offset = 1.15

    # 每次重采样速度指令时，有多大比例的环境被设成“站立”（速度指令强制为 0）
    twist_cmd.rel_standing_envs = 0.2

    # 将 critic中的 foot_height 绑定到 site_names(左右脚的 )上
    cfg.observations["critic"].terms["foot_height"].params["asset_cfg"].site_names = site_names
    # 将 脚摩擦力随机化绑定到脚上
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
    # 将质心随机化 绑定到 torso_link 上
    cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

    # 为了和 flat兼容，去掉 height_scan
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]

    """ ********************步态奖励参数 std(松 代表值大 ) loco motion 仅仅下肢**********************
    1. 站立: 全为 0.05
    2. 走路： 
        knees/hip_pitch std 最松，允许迈步时腿自然弯曲；
        hip_roll/yaw 更紧，减少左右晃、保持步态稳定；
        ankle_roll 很紧，利于平衡；
        ankle_pitch 稍松，方便抬脚；
        waist_roll/pitch 保持紧，保持躯干稳定；
        shoulder_pitch/roll/yaw 适度自由，自然摆臂；
        wrist 松弛 (0.3)，因为不影响平衡。
    3. 跑： 值是走路的 1.5-2 倍，适应更大运动范围。
    """
    cfg.rewards["pose"].params["asset_cfg"].joint_names=G1_LEG_ACTUATOR_EXPR

    cfg.rewards["pose"].params["std_standing"] = {
        ".*_hip_.*": 0.05,
        ".*_knee_.*": 0.05,
        ".*ankle.*": 0.05,
    }
    cfg.rewards["pose"].params["std_walking"] = {
        r".*hip_pitch.*": 0.5,
        r".*hip_roll.*": 0.15,
        r".*hip_yaw.*": 0.15,
        r".*knee.*": 0.5,
        r".*ankle_pitch.*": 0.15,
        r".*ankle_roll.*": 0.1,
    }
    cfg.rewards["pose"].params["std_running"] = {
        # Lower body.
        r".*hip_pitch.*": 0.5,
        r".*hip_roll.*": 0.25,
        r".*hip_yaw.*": 0.25,
        r".*knee.*": 0.5,
        r".*ankle_pitch.*": 0.25,
        r".*ankle_roll.*": 0.1,
    }

    # body_orientation_l2奖励函数绑定 torso_link
    cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("torso_link",)
    # body_ang_vel奖励函数绑定 torso_link
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
    # foot_clearance 和 foot_slip 奖励函数绑定 左右脚 site
    cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
    cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names
    # self_collisions 奖励函数绑定 self_collision_cfg
    # 自碰撞惩罚（力 > 10 才罚，权重 -1）
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
    )
    
    # 8月20日修改，stand_still奖励函数只控下肢
    cfg.rewards["stand_still"].params["asset_cfg"].joint_names = G1_LEG_ACTUATOR_EXPR
    print(
        "[INFO] stand_still joint_names (traffic):",
        cfg.rewards["stand_still"].params["asset_cfg"].joint_names,
    )

    # 8月24日修改，增加track_linear_velocity 奖励函数权重(1.0->1.5->1.25->1)
    # 8月26日修改，修改track_linear_velocity 奖励函数权重(1->)，因为训练时候的motion 换成了 插帧生成的csv，
    cfg.rewards["track_linear_velocity"].weight = 1
    print(
        "[INFO] track_linear_velocity weight (traffic):",
        cfg.rewards["track_linear_velocity"].weight,
    )

    # 演示覆盖
    if play:
        # episode 几乎不结束
        cfg.episode_length_s = int(1e9)

        # 关掉 actor 观测噪声
        cfg.observations["actor"].enable_corruption = False

        # 去掉推机器人事件
        cfg.events.pop("push_robot", None)
        # 清空课程
        cfg.curriculum = {}
        # 重置时随机换地形
        cfg.events["randomize_terrain"] = EventTermCfg(
            func=envs_mdp.randomize_terrain,
            mode="reset",
            params={},
        )

        # 关掉地形课程；固定 5×5 小地图，边界 10m
        if cfg.scene.terrain is not None:
            if cfg.scene.terrain.terrain_generator is not None:
                cfg.scene.terrain.terrain_generator.curriculum = False
                cfg.scene.terrain.terrain_generator.num_cols = 5
                cfg.scene.terrain.terrain_generator.num_rows = 5
                cfg.scene.terrain.terrain_generator.border_width = 10.0

                cfg.sim.nconmax = None
        
        cfg.events.pop("base_com", None)

        cfg.events["play_arm_csv"].params["play_prob"] = 1.0
        cfg.events["play_arm_csv"].params["random_start"] = False  # 从头播，容易看见动作
        # cfg.events.pop("encoder_bias", None)  # 模拟关节编码器零位误差。启动时给各关节随机加一点偏置

    return cfg



# 平坦地面
def unitree_g1_12dof_traffic_flat_env_cfg(play:bool=False)->ManagerBasedRlEnvCfg:
    cfg = unitree_g1_12dof_traffic_rough_env_cfg(play=play)

    # 约束 Jacobian 最大非零数上限
    cfg.sim.njmax = 300  
    # CCD 迭代从 rough 的 500 降到 50
    cfg.sim.mujoco.ccd_iterations = 50
    # 接触传感器最大匹配数
    cfg.sim.contact_sensor_maxmatch = 64
    # 不设置最大接触数（用默认）
    cfg.sim.nconmax = None

    # 切换到平坦地形
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None  # 关掉程序化粗糙地形生成器

    # 去掉高度扫描（平地不需要）
    cfg.scene.sensors = tuple(
        s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
    )
    # 关掉 critic 和 actor 中的高度扫描观测
    # del cfg.observations["actor"].terms["height_scan"]
    # del cfg.observations["critic"].terms["height_scan"]

    # rough中已经去掉了，再del 会报错
    cfg.observations["actor"].terms.pop("height_scan", None)
    cfg.observations["critic"].terms.pop("height_scan", None)
    # 关掉地形课程（平地不需要）
    cfg.curriculum.pop("terrain_levels", None)

    # 演示时指令更温和，不容易给出很大的速度。
    if play: 
        twist_cmd = cfg.commands["twist"]
        assert isinstance(twist_cmd, UniformVelocityCommandCfg)
        twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
        twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
        twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)
    
    return cfg




