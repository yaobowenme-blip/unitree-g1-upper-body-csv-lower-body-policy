#pragma once

#include "ArmMotionPlayer.h"
#include "DeployTrackLogger.h"
#include "FSM/FSMState.h"
#include "deploy_helpers.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include "isaaclab/envs/mdp/terminations.h"

#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

class State_Velocity : public FSMState
{
public:
    State_Velocity(int state_mode, std::string state_string);

    void enter() override;
    void run() override;
    void exit() override;

private:
    void maybe_log_row();
    void ensure_policy_env();

    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env;
    std::thread policy_thread;
    bool policy_thread_running = false;

    DeployTrackLogger logger_;
    std::ofstream action_motor_log_;
    deploy_helpers::LoggingConfig log_cfg_;
    std::filesystem::path session_dir_;
    std::string vel_cmd_source_;
    long step_id_ = 0;
};

REGISTER_FSM(State_Velocity)
