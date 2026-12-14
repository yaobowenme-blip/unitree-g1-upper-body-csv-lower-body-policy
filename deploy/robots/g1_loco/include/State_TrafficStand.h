#pragma once

#include "FSM/FSMState.h"
#include "ArmMotionPlayer.h"

#include <string>
#include <vector>

class State_TrafficStand : public FSMState
{
public:
    State_TrafficStand(int state_mode, std::string state_string);

    void enter() override;
    void run() override;
    void exit() override {}

private:
    ArmMotionPlayer arm_player_;
    std::vector<float> stand_q_;
    std::vector<float> kp_, kd_;

    static constexpr int kNumJoints = 29;
};

REGISTER_FSM(State_TrafficStand)

