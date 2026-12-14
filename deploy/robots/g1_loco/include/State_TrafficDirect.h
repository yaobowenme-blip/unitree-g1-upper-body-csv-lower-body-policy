#pragma once

#include "FSM/State_RLBase.h"
#include "isaaclab/utils/utils.h"
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>

class State_TrafficDirect : public FSMState
{
public: 
    State_TrafficDirect(int state_mode, std::string state_string);

    void enter() override;
    void run() override;
    void exit() override {}

private:
    struct MotionClip
    {
        std::string name;
        float dt = 0.02f;   // 帧间隔， 50HZ
        std::vector<std::vector<float>> frames;  // 每帧14维， 左臂7+右臂7
        float duration() const 
        {
            return frames.empty() ? 0.f : frames.size() * dt;
        }
    };

    enum class Phase {Idle, Playing};

    void load_motion_from_cfg();

    MotionClip load_one_csv(const std::string& path, float dt) const;


    std::vector<float> extract_arm_q(const std::vector<float>& row) const;

    void handle_inputs();
    void start_play(int idx);
    void repeat_current();
    void next_motion();
    void prev_motion();

    std::vector<float> sample_arm_q(float t) const;

    std::vector<MotionClip> motions_;
    std::vector<float> stand_q_;
    std::vector<float> kp_, kd_;

    int current_idx_ = 0;
    Phase phase_ = Phase::Idle;
    double t0_ = 0.0;
    std::vector<float> hold_arm_q_;

    static constexpr int kNumJoints = 29;
    static constexpr int kArmBegin = 15;
    static constexpr int kArmDof = 14;

};

REGISTER_FSM(State_TrafficDirect)
