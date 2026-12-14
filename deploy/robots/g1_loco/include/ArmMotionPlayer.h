#pragma once
#include "FSM/FSMState.h"
#include "isaaclab/utils/utils.h"
#include <string>
#include <vector>
/**
 * 上肢动作播放组件（非 FSM 状态）。
 * - 从 yaml 读 motion_files / motion_dt / arm_joint_ids
 * - update() 处理输入并推进播放
 * - apply_to_cmd() 只覆盖手臂关节
 */
class ArmMotionPlayer
{
public:
    // G1-29 默认手臂索引；其它机型用 yaml 覆盖 arm_joint_ids
    static std::vector<int> DefaultG1ArmJointIds();
    void load_from_cfg(const YAML::Node& cfg, const std::string& log_tag = "ArmMotion");
    // default_arm_q.size() 必须等于 arm_dof()
    void reset(const std::vector<float>& default_arm_q);
    void update();
    void apply_to_cmd(LowCmd_t& lowcmd) const;
    void apply_gains(LowCmd_t& lowcmd,
                     const std::vector<float>& kp,
                     const std::vector<float>& kd) const;
    int arm_dof() const { return (int)arm_joint_ids_.size(); }
    const std::vector<int>& arm_joint_ids() const { return arm_joint_ids_; }
    const std::vector<float>& arm_q() const { return arm_q_; }
    bool empty() const { return motions_.empty(); }
    std::string arm_phase() const { return phase_ == Phase::Playing ? "playing" : "idle"; }
    std::string current_motion_name() const;
private:
    struct MotionClip
    {
        std::string name;
        float dt = 0.02f;
        std::vector<std::vector<float>> frames;  // 每帧 arm_dof 维
        float duration() const
        {
            return frames.empty() ? 0.f : frames.size() * dt;
        }
    };
    enum class Phase { Idle, Playing };
    MotionClip load_one_csv(const std::string& path, float dt) const;
    std::vector<float> extract_arm_q(const std::vector<float>& row) const;
    std::vector<float> sample_arm_q(float t) const;
    void handle_inputs();
    void start_play(int idx);
    void next_motion();
    void prev_motion();
    void repeat_current();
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
