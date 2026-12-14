#include "State_TrafficLoco.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"

#include <stdexcept>

State_TrafficLoco::State_TrafficLoco(int state_mode, std::string state_string)
    : FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];

    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());
    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile(policy_dir / "params" / "deploy.yaml"),
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate)
    );
    env->alg = std::make_unique<isaaclab::OrtRunner>(policy_dir / "exported" / "policy.onnx");

    registered_checks.emplace_back(
        std::make_pair(
            [&]() -> bool { return isaaclab::mdp::bad_orientation(env.get(), 1.0); },
            FSMStringMap.right.at("Passive")
        )
    );

    arm_player_.load_from_cfg(cfg, "TrafficLoco");
}

void State_TrafficLoco::enter()
{
    last_logged_step_ = 0;
    pending_snapshot_ = {};

    logger_.open(param::proj_dir / "logs",
                 env->observation_manager->term_names());

    for (int i = 0; i < (int)env->robot->data.joint_stiffness.size(); ++i) {
        auto& m = lowcmd->msg_.motor_cmd()[i];
        m.kp() = env->robot->data.joint_stiffness[i];
        m.kd() = env->robot->data.joint_damping[i];
        m.dq() = 0;
        m.tau() = 0;
    }

    auto fix_kp = param::config["FSM"]["FixStand"]["kp"].as<std::vector<float>>();
    auto fix_kd = param::config["FSM"]["FixStand"]["kd"].as<std::vector<float>>();
    std::vector<float> arm_kp, arm_kd;
    for (int id : arm_player_.arm_joint_ids()) {
        arm_kp.push_back(fix_kp[id]);
        arm_kd.push_back(fix_kd[id]);
    }
    arm_player_.apply_gains(*lowcmd, arm_kp, arm_kd);

    const auto& q0 = env->robot->data.default_joint_pos;
    std::vector<float> default_arm;
    for (int id : arm_player_.arm_joint_ids()) {
        default_arm.push_back(q0[id]);
    }
    arm_player_.reset(default_arm);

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
            capture_policy_snapshot();
            std::this_thread::sleep_until(sleepTill);
            sleepTill += dt;
        }
    });
}

void State_TrafficLoco::exit()
{
    policy_thread_running = false;
    if (policy_thread.joinable()) {
        policy_thread.join();
    }
    logger_.close();
}

void State_TrafficLoco::capture_policy_snapshot()
{
    TrafficLocoLogSnapshot snapshot;
    snapshot.step_id = env->episode_length;
    snapshot.obs_terms = env->observation_manager->get_named_terms();
    snapshot.policy_raw = env->action_manager->raw_actions();
    snapshot.policy_processed = env->action_manager->processed_actions();

    std::lock_guard<std::mutex> lock(log_mtx_);
    pending_snapshot_.step_id = snapshot.step_id;
    pending_snapshot_.obs_terms = std::move(snapshot.obs_terms);
    pending_snapshot_.policy_raw = std::move(snapshot.policy_raw);
    pending_snapshot_.policy_processed = std::move(snapshot.policy_processed);
}

void State_TrafficLoco::maybe_log_row()
{
    TrafficLocoLogSnapshot snapshot;
    long step_id = 0;
    {
        std::lock_guard<std::mutex> lock(log_mtx_);
        step_id = pending_snapshot_.step_id;
        if (step_id <= last_logged_step_) {
            return;
        }
        snapshot = pending_snapshot_;
    }

    snapshot.fsm_state = "TrafficLoco";
    snapshot.arm_phase = arm_player_.arm_phase();
    snapshot.arm_motion_name = arm_player_.current_motion_name();

    if (!lowstate) {
        return;
    }

    std::lock_guard<std::mutex> state_lock(lowstate->mutex_);
    logger_.write_row(snapshot, *lowcmd, *lowstate);
    last_logged_step_ = step_id;
}

void State_TrafficLoco::run()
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

    arm_player_.update();
    arm_player_.apply_to_cmd(*lowcmd);

    maybe_log_row();
}
