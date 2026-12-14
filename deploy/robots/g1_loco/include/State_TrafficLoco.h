#pragma once

#include "FSM/FSMState.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include "isaaclab/envs/mdp/terminations.h"
#include "ArmMotionPlayer.h"
#include "TrafficLocoLogger.h"

#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class State_TrafficLoco : public FSMState
{
public:
    State_TrafficLoco(int state_mode, std::string state_string);

    void enter() override;
    void run() override;
    void exit() override;

private:
    void capture_policy_snapshot();
    void maybe_log_row();

    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env;
    std::thread policy_thread;
    bool policy_thread_running = false;

    ArmMotionPlayer arm_player_;
    TrafficLocoLogger logger_;
    std::mutex log_mtx_;
    TrafficLocoLogSnapshot pending_snapshot_;
    long last_logged_step_ = 0;
};

REGISTER_FSM(State_TrafficLoco)
