#pragma once

#include "ArmMotionPlayer.h"
#include "DeployTrackLogger.h"
#include "FSM/FSMState.h"
#include "deploy_helpers.h"

#include <string>
#include <vector>

class State_ArmPreview : public FSMState
{
public:
    State_ArmPreview(int state_mode, std::string state_string);

    void enter() override;
    void run() override;
    void exit() override;

private:
    void maybe_log_row();

    ArmMotionPlayer arm_player_;
    DeployTrackLogger logger_;
    deploy_helpers::LoggingConfig log_cfg_;
    std::filesystem::path session_dir_;
    std::vector<float> stand_q_;
    std::vector<float> kp_;
    std::vector<float> kd_;
    long step_id_ = 0;
};

REGISTER_FSM(State_ArmPreview)
