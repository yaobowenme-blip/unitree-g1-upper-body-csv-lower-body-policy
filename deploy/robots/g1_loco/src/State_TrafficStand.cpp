#include "State_TrafficStand.h"

#include <stdexcept>

State_TrafficStand::State_TrafficStand(int state_mode, std::string state_string)
    : FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];

    // 全身底图 stand_q_
    if (cfg["stand_pos"]) {
        stand_q_ = cfg["stand_pos"].as<std::vector<float>>();
    } else {
        auto qs = param::config["FSM"]["FixStand"]["qs"].as<std::vector<std::vector<float>>>();
        stand_q_ = qs.back();
    }
    if ((int)stand_q_.size() != kNumJoints) {
        throw std::runtime_error("TrafficStand: stand_pos must have 29 joints");
    }

    // 增益归状态
    kp_ = cfg["kp"] ? cfg["kp"].as<std::vector<float>>()
                    : param::config["FSM"]["FixStand"]["kp"].as<std::vector<float>>();
    kd_ = cfg["kd"] ? cfg["kd"].as<std::vector<float>>()
                    : param::config["FSM"]["FixStand"]["kd"].as<std::vector<float>>();
    if ((int)kp_.size() != kNumJoints || (int)kd_.size() != kNumJoints) {
        throw std::runtime_error("TrafficStand: kp/kd must have 29 values");
    }

    // 上肢组件：CSV / motion_dt / arm_joint_ids
    arm_player_.load_from_cfg(cfg, "TrafficStand");
}

void State_TrafficStand::enter()
{
    step_id_ = 0;
    logger_.open(param::proj_dir / "logs",
                 /*obs_term_names=*/{},
                 /*session_prefix=*/"traffic_stand");

    for (int i = 0; i < kNumJoints; ++i) {
        auto& m = lowcmd->msg_.motor_cmd()[i];
        m.kp() = kp_[i];
        m.kd() = kd_[i];
        m.dq() = 0;
        m.tau() = 0;
    }

    // 从底图截手臂默认角，交给组件
    std::vector<float> default_arm;
    default_arm.reserve(arm_player_.arm_dof());
    for (int id : arm_player_.arm_joint_ids()) {
        default_arm.push_back(stand_q_[id]);
    }
    arm_player_.reset(default_arm);
}

void State_TrafficStand::exit()
{
    logger_.close();
}

void State_TrafficStand::run()
{
    // 1) 先铺全身底图（含默认臂）
    for (int i = 0; i < kNumJoints; ++i) {
        lowcmd->msg_.motor_cmd()[i].q() = stand_q_[i];
    }

    // 2) 再盖手臂层
    arm_player_.update();
    arm_player_.apply_to_cmd(*lowcmd);

    // 3) 写日志（无 policy / obs，与 TrafficLoco 同格式）
    if (logger_.is_open() && lowstate) {
        TrafficLocoLogSnapshot snapshot;
        snapshot.step_id = ++step_id_;
        snapshot.fsm_state = "TrafficStand";
        snapshot.arm_phase = arm_player_.arm_phase();
        snapshot.arm_motion_name = arm_player_.current_motion_name();

        std::lock_guard<std::mutex> state_lock(lowstate->mutex_);
        logger_.write_row(snapshot, *lowcmd, *lowstate);
    }
}
