from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

def unitree_g1_loco_traffic_ppo_runner_cfg()->RslRlOnPolicyRunnerCfg:
    """G1 lower-body locomotion + traffic gesture (mode-bound zero velocity)."""

    return RslRlOnPolicyRunnerCfg(
        actor = RslRlModelCfg(
            hidden_dims = (512, 256, 128),
            activation = "elu",
            obs_normalization = True,  # 在线归一化
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type":"scalar",
            },
        ),
        critic = RslRlModelCfg(
            hidden_dims = (512, 256, 128),
            activation = "elu",
            obs_normalization = True,  # 在线归一化
        ),
        algorithm = RslRlPpoAlgorithmCfg(

            # Critic 价值损失在总 loss 里的权重。越大，越强调把 (V(s)) 估准。
            value_loss_coef = 1.0,  

            # 价值函数也做类似 PPO 的裁剪更新，避免 (V) 一次改太猛。
            use_clipped_value_loss = True,

            # PPO 的 (\epsilon)：新旧策略比值限制在 ([1-\epsilon, 1+\epsilon])，防止策略更新过大。
            clip_param = 0.2,

            # 熵奖励系数。越大越鼓励探索（动作更随机）；太小容易过早收敛。
            entropy_coef = 0.01,

            # 采完一批数据后，用这批数据重复训练 5 遍。
            num_learning_epochs = 5,

            # 把这批数据切成 4 个 mini-batch 做梯度更新。
            num_mini_batches = 4,
            
            learning_rate = 1.0e-3,

            # 按 KL 散度自适应调学习率：更新太大就降 lr，太小可升 lr。
            schedule = "adaptive",

            # 折扣因子 (\gamma)：越关心长期回报；接近 1 看得更远。
            gamma = 0.99,

            # GAE 的 (\lambda)：优势估计里 bias–variance 折中；越大方差越大、偏差越小。
            lam = 0.95,

            # 期望的策略更新 KL。配合 adaptive：实际 KL 明显高于它就缩小 lr。
            desired_kl = 0.01,

            # 梯度裁剪上限，防止梯度爆炸。
            max_grad_norm = 1.0,
        ),
        experiment_name = "g1_loco_traffic_velocity",
        save_interval = 200,
        num_steps_per_env = 24, 
        max_iterations = 30001,
    )
    