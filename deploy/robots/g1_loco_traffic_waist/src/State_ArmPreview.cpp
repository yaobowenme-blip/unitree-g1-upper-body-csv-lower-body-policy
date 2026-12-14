#include "State_ArmPreview.h"
#include "log_collectors.h"

State_ArmPreview::State_ArmPreview(int state_mode, std::string state_string)
    : FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];

    if (cfg["stand_pos"]) {
        stand_q_ = cfg["stand_pos"].as<std::vector<float>>();
    } else {
        auto qs = param::config["FSM"]["FixStand"]["qs"].as<std::vector<std::vector<float>>>();
        stand_q_ = qs.back();
    }
    if ((int)stand_q_.size() != deploy_helpers::kNumJoints) {
        throw std::runtime_error("ArmPreview: stand_pos must have 29 joints");
    }

    kp_ = cfg["kp"] ? cfg["kp"].as<std::vector<float>>()
                    : param::config["FSM"]["FixStand"]["kp"].as<std::vector<float>>();
    kd_ = cfg["kd"] ? cfg["kd"].as<std::vector<float>>()
                    : param::config["FSM"]["FixStand"]["kd"].as<std::vector<float>>();
    if ((int)kp_.size() != deploy_helpers::kNumJoints || (int)kd_.size() != deploy_helpers::kNumJoints) {
        throw std::runtime_error("ArmPreview: kp/kd must have 29 values");
    }

    log_cfg_ = deploy_helpers::load_logging_config(cfg);
    arm_player_.load_from_cfg(cfg, "ArmPreview");
}

void State_ArmPreview::enter()
{
    step_id_ = 0;
    const auto cfg = param::config["FSM"][getStateString()];

    if (log_cfg_.enabled) {
        session_dir_ = deploy_helpers::make_session_dir(getStateString(), "arm_only");
        if (log_cfg_.write_meta) {
            deploy_helpers::write_meta_file(session_dir_, getStateString(), cfg, "none");
        }
        logger_.open(session_dir_, log_cfg_, /*include_target_csv_hold=*/true);
    }

    // Re-enable motors (same as Passive mode list) — required if previous state
    // left mode unset / zero on some joints.
    if (param::config["FSM"]["Passive"]["mode"]) {
        auto modes = param::config["FSM"]["Passive"]["mode"].as<std::vector<int>>();
        for (int i = 0; i < (int)modes.size() && i < deploy_helpers::kNumJoints; ++i) {
            lowcmd->msg_.motor_cmd()[i].mode() = modes[i];
        }
    } else {
        for (int i = 0; i < deploy_helpers::kNumJoints; ++i) {
            lowcmd->msg_.motor_cmd()[i].mode() = 1;
        }
    }

    for (int i = 0; i < deploy_helpers::kNumJoints; ++i) {
        auto& m = lowcmd->msg_.motor_cmd()[i];
        m.kp() = kp_[i];
        m.kd() = kd_[i];
        m.dq() = 0;
        m.tau() = 0;
    }

    std::vector<float> default_arm;
    default_arm.reserve(arm_player_.arm_dof());
    for (int id : arm_player_.arm_joint_ids()) {
        default_arm.push_back(stand_q_[id]);
    }
    arm_player_.reset(default_arm);

    // Auto-start first/current clip so entering ArmPreview immediately plays.
    if (!arm_player_.empty()) {
        arm_player_.start_play();
    } else {
        spdlog::warn("ArmPreview: no motion_files — standing only");
    }
}

void State_ArmPreview::exit()
{
    logger_.close();
}

void State_ArmPreview::maybe_log_row()
{
    if (!logger_.is_open() || !lowstate) {
        return;
    }

    const bool playing = arm_player_.is_playing();
    const int motion_id = playing ? arm_player_.current_motion_id() : -1;
    const std::string motion_name = playing ? arm_player_.current_motion_name() : "";
    const int motion_frame = arm_player_.current_motion_frame();
    const float motion_t = arm_player_.current_motion_t();
    std::vector<float> target_csv_q;
    if (playing) {
        target_csv_q = arm_player_.current_csv_hold_q();
    }

    const std::string phase = deploy_helpers::arm_preview_phase(playing);

    std::vector<float> target_q;
    std::vector<float> actual_q;
    {
        std::lock_guard<std::mutex> state_lock(lowstate->mutex_);
        target_q = log_collectors::joint_targets_from_cmd(*lowcmd);
        actual_q = log_collectors::joint_actuals_from_state(*lowstate);
    }

    logger_.write_row(
        ++step_id_,
        getStateString(),
        phase,
        motion_id,
        motion_name,
        motion_frame,
        motion_t,
        "none",
        log_collectors::kNaN,
        log_collectors::kNaN,
        log_collectors::kNaN,
        log_collectors::kNaN,
        log_collectors::kNaN,
        log_collectors::kNaN,
        target_q,
        actual_q,
        target_csv_q);
}

void State_ArmPreview::run()
{
    // Keep gains sticky every tick (in case another writer cleared them).
    for (int i = 0; i < deploy_helpers::kNumJoints; ++i) {
        auto& m = lowcmd->msg_.motor_cmd()[i];
        m.kp() = kp_[i];
        m.kd() = kd_[i];
        m.dq() = 0;
        m.tau() = 0;
        m.q() = stand_q_[i];
    }

    arm_player_.update();
    arm_player_.apply_to_cmd(*lowcmd);

    maybe_log_row();
}
