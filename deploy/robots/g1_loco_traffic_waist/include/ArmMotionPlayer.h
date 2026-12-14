#pragma once

#include "FSM/FSMState.h"
#include "isaaclab/utils/utils.h"

#include <limits>
#include <string>
#include <vector>

class ArmMotionPlayer
{
public:
    static std::vector<int> DefaultG1ArmJointIds();

    void load_from_cfg(const YAML::Node& cfg, const std::string& log_tag = "ArmMotion");
    void reset(const std::vector<float>& default_arm_q);
    /** Start / restart the current clip (or idx). No-op if no motions loaded. */
    void start_play(int idx = -1);
    void update();
    void apply_to_cmd(LowCmd_t& lowcmd) const;
    void apply_gains(LowCmd_t& lowcmd,
                     const std::vector<float>& kp,
                     const std::vector<float>& kd) const;

    int arm_dof() const { return (int)arm_joint_ids_.size(); }
    const std::vector<int>& arm_joint_ids() const { return arm_joint_ids_; }
    const std::vector<float>& arm_q() const { return arm_q_; }
    bool empty() const { return motions_.empty(); }
    bool is_playing() const { return phase_ == Phase::Playing; }
    std::string arm_phase() const { return is_playing() ? "arm_playing" : "arm_idle"; }
    int current_motion_id() const { return current_idx_; }
    std::string current_motion_name() const;
    int current_motion_frame() const;
    float current_motion_t() const;
    std::vector<float> current_csv_hold_q() const;

private:
    struct MotionClip
    {
        std::string name;
        float dt = 0.02f;
        std::vector<std::vector<float>> frames;
        float duration() const { return frames.empty() ? 0.f : frames.size() * dt; }
    };

    enum class Phase { Idle, Playing };

    MotionClip load_one_csv(const std::string& path, float dt) const;
    std::vector<float> extract_arm_q(const std::vector<float>& row) const;
    std::vector<float> sample_arm_q(float t) const;
    std::vector<float> csv_hold_q(float t) const;
    void handle_inputs();
    void next_motion();
    void prev_motion();
    void repeat_current();
    float playback_t() const;

    std::vector<int> arm_joint_ids_;
    std::vector<MotionClip> motions_;
    int current_idx_ = 0;
    Phase phase_ = Phase::Idle;
    double t0_ = 0.0;
    std::vector<float> default_arm_q_;
    std::vector<float> hold_arm_q_;
    std::vector<float> arm_q_;
    std::string log_tag_ = "ArmMotion";
};
