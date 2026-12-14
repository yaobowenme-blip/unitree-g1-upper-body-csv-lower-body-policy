#include "State_Velocity.h"
#include "log_collectors.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"

#include <limits>

namespace deploy_velocity {
std::vector<float> g_fixed_cmd = {0.f, 0.f, 0.f};
}

namespace isaaclab {
REGISTER_OBSERVATION(config_velocity_commands)
{
    return deploy_velocity::g_fixed_cmd;
}
}

State_Velocity::State_Velocity(int state_mode, std::string state_string)
    : FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];
    const auto policy_onnx = deploy_helpers::require_policy_onnx(cfg);
    const auto deploy_params = deploy_helpers::require_deploy_params(cfg);

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile(deploy_params.string()),
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate));
    env->alg = std::make_unique<isaaclab::OrtRunner>(policy_onnx);

    vel_cmd_source_ = cfg["vel_cmd_source"] ? cfg["vel_cmd_source"].as<std::string>() : "xbox";
    if (vel_cmd_source_ == "config") {
        if (!cfg["vel_cmd_fixed"]) {
            throw std::runtime_error("State_Velocity: vel_cmd_fixed required when vel_cmd_source=config");
        }
        deploy_velocity::g_fixed_cmd = cfg["vel_cmd_fixed"].as<std::vector<float>>();
        if (deploy_velocity::g_fixed_cmd.size() != 3) {
            throw std::runtime_error("State_Velocity: vel_cmd_fixed must have 3 elements");
        }
    }

    log_cfg_ = deploy_helpers::load_logging_config(cfg);

    registered_checks.emplace_back(
        std::make_pair(
            [&]() -> bool { return isaaclab::mdp::bad_orientation(env.get(), 1.0); },
            FSMStringMap.right.at("Passive")));
}

void State_Velocity::enter()
{
    step_id_ = 0;
    const auto cfg = param::config["FSM"][getStateString()];
    const auto policy_onnx = deploy_helpers::require_policy_onnx(cfg);

    if (log_cfg_.enabled) {
        session_dir_ = deploy_helpers::make_session_dir(
            getStateString(),
            deploy_helpers::session_tag_from_policy(policy_onnx));
        if (log_cfg_.write_meta) {
            deploy_helpers::write_meta_file(session_dir_, getStateString(), cfg, vel_cmd_source_);
        }
        logger_.open(session_dir_, log_cfg_, /*include_target_csv_hold=*/false);
    }

    for (int i = 0; i < (int)env->robot->data.joint_stiffness.size(); ++i) {
        auto& m = lowcmd->msg_.motor_cmd()[i];
        m.kp() = env->robot->data.joint_stiffness[i];
        m.kd() = env->robot->data.joint_damping[i];
        m.dq() = 0;
        m.tau() = 0;
    }

    env->robot->update();
    policy_thread_running = true;
    policy_thread = std::thread([this] {
        using clock = std::chrono::high_resolution_clock;
        const std::chrono::duration<double> desiredDuration(env->step_dt);
        const auto dt = std::chrono::duration_cast<clock::duration>(desiredDuration);
        auto sleepTill = clock::now() + dt;
        env->reset();
        while (policy_thread_running) {
            env->step();
            std::this_thread::sleep_until(sleepTill);
            sleepTill += dt;
        }
    });
}

void State_Velocity::exit()
{
    policy_thread_running = false;
    if (policy_thread.joinable()) {
        policy_thread.join();
    }
    logger_.close();
}

void State_Velocity::maybe_log_row()
{
    if (!logger_.is_open() || !lowstate) {
        return;
    }

    float cmd_vx = 0.f;
    float cmd_vy = 0.f;
    float cmd_yaw = 0.f;
    if (vel_cmd_source_ == "config") {
        cmd_vx = deploy_velocity::g_fixed_cmd[0];
        cmd_vy = deploy_velocity::g_fixed_cmd[1];
        cmd_yaw = deploy_velocity::g_fixed_cmd[2];
    } else {
        const auto cmd = log_collectors::read_velocity_cmd_from_env(env.get());
        cmd_vx = cmd[0];
        cmd_vy = cmd[1];
        cmd_yaw = cmd[2];
    }

    float act_vx = log_collectors::kNaN;
    float act_vy = log_collectors::kNaN;
    float act_yaw = log_collectors::kNaN;

    std::vector<float> target_q;
    std::vector<float> actual_q;
    {
        std::lock_guard<std::mutex> state_lock(lowstate->mutex_);
        log_collectors::read_actual_vel_from_imu(*lowstate, act_vx, act_vy, act_yaw);
        target_q = log_collectors::joint_targets_from_cmd(*lowcmd);
        actual_q = log_collectors::joint_actuals_from_state(*lowstate);
    }

    const std::string phase = log_collectors::velocity_phase(cmd_vx, cmd_vy, cmd_yaw);
    logger_.write_row(
        ++step_id_,
        getStateString(),
        phase,
        -1,
        "",
        -1,
        log_collectors::kNaN,
        vel_cmd_source_,
        cmd_vx,
        cmd_vy,
        cmd_yaw,
        act_vx,
        act_vy,
        act_yaw,
        target_q,
        actual_q,
        {});
}

void State_Velocity::run()
{
    const auto q_des = env->action_manager->processed_actions();
    const auto& ids = env->robot->data.joint_ids_map;
    const auto& q0 = env->robot->data.default_joint_pos;

    for (int i = 0; i < (int)ids.size(); ++i) {
        lowcmd->msg_.motor_cmd()[(int)ids[i]].q() = q0[i];
    }
    for (int i = 0; i < (int)q_des.size(); ++i) {
        lowcmd->msg_.motor_cmd()[(int)ids[i]].q() = q_des[i];
    }

    maybe_log_row();
}
