#include "ArmMotionPlayer.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <spdlog/spdlog.h>
#include <stdexcept>

namespace {
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
}

std::vector<int> ArmMotionPlayer::DefaultG1ArmJointIds()
{
    return {15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28};
}

std::string ArmMotionPlayer::current_motion_name() const
{
    if (motions_.empty()) {
        return "";
    }
    return motions_[current_idx_].name;
}

float ArmMotionPlayer::playback_t() const
{
    if (phase_ != Phase::Playing || motions_.empty()) {
        return kNaN;
    }
    const double now = (double)unitree::common::GetCurrentTimeMillisecond() * 1e-3;
    return (float)(now - t0_);
}

int ArmMotionPlayer::current_motion_frame() const
{
    if (!is_playing() || motions_.empty()) {
        return -1;
    }
    const float t = playback_t();
    const auto& clip = motions_[current_idx_];
    if (t <= 0.f) {
        return 0;
    }
    if (t >= clip.duration()) {
        return (int)clip.frames.size() - 1;
    }
    return (int)std::floor(t / clip.dt);
}

float ArmMotionPlayer::current_motion_t() const
{
    return playback_t();
}

std::vector<float> ArmMotionPlayer::current_csv_hold_q() const
{
    if (!is_playing()) {
        return {};
    }
    return csv_hold_q(playback_t());
}

void ArmMotionPlayer::load_from_cfg(const YAML::Node& cfg, const std::string& log_tag)
{
    log_tag_ = log_tag;
    motions_.clear();

    if (cfg["arm_joint_ids"]) {
        arm_joint_ids_ = cfg["arm_joint_ids"].as<std::vector<int>>();
    } else {
        arm_joint_ids_ = DefaultG1ArmJointIds();
    }
    if (arm_joint_ids_.empty()) {
        throw std::runtime_error(log_tag_ + ": arm_joint_ids is empty");
    }

    const float default_dt = cfg["motion_dt"] ? cfg["motion_dt"].as<float>() : 0.02f;

    if (cfg["motion_files"]) {
        for (const auto& node : cfg["motion_files"]) {
            std::filesystem::path p = node.as<std::string>();
            if (!p.is_absolute()) {
                p = param::proj_dir / p;
            }
            motions_.push_back(load_one_csv(p.string(), default_dt));
            spdlog::info("{}: loaded '{}' frames={} duration={:.2f}s arm_dof={}",
                         log_tag_,
                         motions_.back().name,
                         motions_.back().frames.size(),
                         motions_.back().duration(),
                         arm_dof());
        }
    } else {
        spdlog::warn("{}: no motion_files in cfg", log_tag_);
    }
}

void ArmMotionPlayer::reset(const std::vector<float>& default_arm_q)
{
    if ((int)default_arm_q.size() != arm_dof()) {
        throw std::runtime_error(
            log_tag_ + ": default_arm_q size mismatch, expect " +
            std::to_string(arm_dof()));
    }
    default_arm_q_ = default_arm_q;
    hold_arm_q_ = default_arm_q;
    arm_q_ = default_arm_q;
    phase_ = Phase::Idle;

    if (!motions_.empty()) {
        spdlog::info("{}: idle. motions={}, current='{}'. "
                     "RB+Right/n next, RB+Left/p prev, RB+A/r repeat",
                     log_tag_, motions_.size(), motions_[current_idx_].name);
    }
}

void ArmMotionPlayer::update()
{
    handle_inputs();

    if (phase_ == Phase::Playing && !motions_.empty()) {
        const float t = playback_t();
        const float dur = motions_[current_idx_].duration();
        if (t >= dur) {
            arm_q_ = default_arm_q_;
            hold_arm_q_ = default_arm_q_;
            phase_ = Phase::Idle;
        } else {
            arm_q_ = sample_arm_q(t);
        }
    } else {
        arm_q_ = hold_arm_q_;
    }
}

void ArmMotionPlayer::apply_to_cmd(LowCmd_t& lowcmd) const
{
    for (int i = 0; i < arm_dof(); ++i) {
        lowcmd.msg_.motor_cmd()[arm_joint_ids_[i]].q() = arm_q_[i];
    }
}

void ArmMotionPlayer::apply_gains(LowCmd_t& lowcmd,
                                  const std::vector<float>& kp,
                                  const std::vector<float>& kd) const
{
    if ((int)kp.size() != arm_dof() || (int)kd.size() != arm_dof()) {
        throw std::runtime_error(log_tag_ + ": arm kp/kd size must equal arm_dof");
    }
    for (int i = 0; i < arm_dof(); ++i) {
        auto& m = lowcmd.msg_.motor_cmd()[arm_joint_ids_[i]];
        m.kp() = kp[i];
        m.kd() = kd[i];
    }
}

ArmMotionPlayer::MotionClip
ArmMotionPlayer::load_one_csv(const std::string& path, float dt) const
{
    MotionClip clip;
    clip.name = std::filesystem::path(path).stem().string();
    clip.dt = dt;

    const auto rows = isaaclab::load_csv(path);
    if (rows.empty()) {
        throw std::runtime_error(log_tag_ + ": empty csv " + path);
    }
    for (const auto& row : rows) {
        clip.frames.push_back(extract_arm_q(row));
    }
    return clip;
}

std::vector<float>
ArmMotionPlayer::extract_arm_q(const std::vector<float>& row) const
{
    const int n = arm_dof();
    std::vector<float> arm(n, 0.f);

    if ((int)row.size() == n) {
        return row;
    }
    if ((int)row.size() == 3 + n) {
        for (int i = 0; i < n; ++i) {
            arm[i] = row[3 + i];
        }
        return arm;
    }
    if ((int)row.size() >= 7 + 29) {
        for (int i = 0; i < n; ++i) {
            arm[i] = row[7 + arm_joint_ids_[i]];
        }
        return arm;
    }

    int max_id = 0;
    for (int id : arm_joint_ids_) {
        max_id = std::max(max_id, id);
    }
    if ((int)row.size() > max_id) {
        for (int i = 0; i < n; ++i) {
            arm[i] = row[arm_joint_ids_[i]];
        }
        return arm;
    }

    throw std::runtime_error(
        log_tag_ + ": unsupported csv cols=" + std::to_string(row.size()) +
        " arm_dof=" + std::to_string(n));
}

void ArmMotionPlayer::start_play(int idx)
{
    if (motions_.empty()) {
        spdlog::warn("{}: start_play ignored — no motion_files loaded", log_tag_);
        return;
    }
    if (idx < 0) {
        idx = current_idx_;
    }
    current_idx_ = (idx % (int)motions_.size() + (int)motions_.size()) % (int)motions_.size();
    phase_ = Phase::Playing;
    t0_ = (double)unitree::common::GetCurrentTimeMillisecond() * 1e-3;
    spdlog::info("{}: play [{}] '{}' ({:.2f}s)",
                 log_tag_,
                 current_idx_,
                 motions_[current_idx_].name,
                 motions_[current_idx_].duration());
}

void ArmMotionPlayer::repeat_current() { start_play(current_idx_); }

void ArmMotionPlayer::next_motion()
{
    if (motions_.empty()) {
        return;
    }
    start_play(current_idx_ + 1);
}

void ArmMotionPlayer::prev_motion()
{
    if (motions_.empty()) {
        return;
    }
    start_play(current_idx_ - 1);
}

void ArmMotionPlayer::handle_inputs()
{
    if (FSMState::lowstate) {
        auto& joy = FSMState::lowstate->joystick;
        if (joy.RB.pressed && joy.right.on_pressed) {
            next_motion();
        }
        if (joy.RB.pressed && joy.left.on_pressed) {
            prev_motion();
        }
        if (joy.RB.pressed && joy.A.on_pressed) {
            repeat_current();
        }
    }

    if (FSMState::keyboard && FSMState::keyboard->on_pressed) {
        const auto& k = FSMState::keyboard->key();
        if (k == "n") {
            next_motion();
        }
        if (k == "p") {
            prev_motion();
        }
        if (k == "r") {
            repeat_current();
        }
    }
}

std::vector<float> ArmMotionPlayer::sample_arm_q(float t) const
{
    const auto& clip = motions_[current_idx_];
    if (clip.frames.empty()) {
        return hold_arm_q_;
    }
    if (t <= 0.f) {
        return clip.frames.front();
    }
    if (t >= clip.duration()) {
        return clip.frames.back();
    }

    const float f = t / clip.dt;
    const int i0 = std::min((int)std::floor(f), (int)clip.frames.size() - 1);
    const int i1 = std::min(i0 + 1, (int)clip.frames.size() - 1);
    const float a = f - i0;

    std::vector<float> out(arm_dof());
    for (int j = 0; j < arm_dof(); ++j) {
        out[j] = clip.frames[i0][j] * (1.f - a) + clip.frames[i1][j] * a;
    }
    return out;
}

std::vector<float> ArmMotionPlayer::csv_hold_q(float t) const
{
    const auto& clip = motions_[current_idx_];
    if (clip.frames.empty()) {
        return hold_arm_q_;
    }
    if (t <= 0.f) {
        return clip.frames.front();
    }
    if (t >= clip.duration()) {
        return clip.frames.back();
    }
    const int i0 = std::min((int)std::floor(t / clip.dt), (int)clip.frames.size() - 1);
    return clip.frames[i0];
}
