#include "State_TrafficDirect.h"
#include <spdlog/spdlog.h>  // c++日志库
#include <filesystem>
#include <stdexcept>

State_TrafficDirect::State_TrafficDirect(int state_mode, std::string state_string)
    : FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];

    if (cfg["stand_pos"]) {
        stand_q_ = cfg["stand_pos"].as<std::vector<float>>();

    } else {
        auto qs = param::config["FSM"]["FixStand"]["qs"].as<std::vector<std::vector<float>>>();
        stand_q_ = qs.back();

    }

    if ((int)stand_q_.size() != kNumJoints) {
        throw std::runtime_error("TrafficDirect: stand_pos must have 29 joints");
    }

    if (cfg["kp"]) kp_ = cfg["kp"].as<std::vector<float>>();
    else kp_ = param::config["FSM"]["FixStand"]["kp"].as<std::vector<float>>();

    if (cfg["kd"]) kd_ = cfg["kd"].as<std::vector<float>>();
    else kd_ = param::config["FSM"]["FixStand"]["kd"].as<std::vector<float>>();

    float default_dt = cfg["motion_dt"] ? cfg["motion_dt"].as<float>() : 0.02f;

    if (cfg["motion_files"]) {
        for (const auto& node : cfg["motion_files"]) {
            std::filesystem::path p = node.as<std::string>();
            if (!p.is_absolute()) p = param::proj_dir / p;
            motions_.push_back(load_one_csv(p.string(), default_dt));
            spdlog::info("TrafficDirect: loaded '{}' frames={} duration={:.2f}s",
                motions_.back().name,
                motions_.back().frames.size(),
                motions_.back().duration());
        }
    } else {
        spdlog::warn("TrafficDirect: no motion files found");
    }

    hold_arm_q_.assign(stand_q_.begin() + kArmBegin,
                       stand_q_.begin() + kArmBegin + kArmDof);
}

State_TrafficDirect::MotionClip
State_TrafficDirect::load_one_csv(const std::string& path, float dt) const{
    MotionClip clip;
    clip.name = std::filesystem::path(path).stem().string();
    clip.dt = dt;

    auto rows = isaaclab::load_csv(path);
    if(rows.empty()){
        throw std::runtime_error("TrafficDirect: empty csv " + path);
    }

    for (const auto& row : rows) {
        clip.frames.push_back(extract_arm_q(row));
    }
    return clip;
}

// 统一列格式
std::vector<float>
State_TrafficDirect::extract_arm_q(const std::vector<float>& row) const{
    std::vector<float> arm(kArmDof, 0.f);

    // 仅上肢 csv
    if ((int)row.size() == kArmDof){
        return row;
    }

    // 上肢+腰
    if ((int)row.size() == 17) {
        // 若前 3 是腰：只要手臂则取 row[3]..row[16]
        for (int i = 0; i < kArmDof; ++i) arm[i] = row[3 + i];
        return arm;
    }

    // csv 数据是 7+ 29
    if ((int)row.size() >= 36){
        for (int i = 0; i < kArmDof; ++i) 
            arm[i] = row[7 + kArmBegin + i];
        return arm;
    }

    // 整行至少 29 维关节角，取 [15,28]
    if ((int)row.size() >= kNumJoints) {
        for (int i = 0; i < kArmDof; ++i)
            arm[i] = row[kArmBegin + i];
        return arm;
    }

    throw std::runtime_error(
        "TrafficDirect: unsupported csv cols=" + std::to_string(row.size()) +
        " (expect 14 / 17 / 29 / >=36)");

}

// 进入状态
void State_TrafficDirect::enter()
{
    for (int i =0; i < (int)kp_.size(); ++i) {
        auto& m = lowcmd->msg_.motor_cmd()[i];
        m.kp() = kp_[i];
        m.kd() = kd_[i];
        m.dq() = 0;
        m.tau()=0;
    }

    phase_ = Phase::Idle;
    hold_arm_q_.assign(stand_q_.begin() + kArmBegin,
                       stand_q_.begin() + kArmBegin + kArmDof);
    
    if (!motions_.empty()) {
        spdlog::info("TrafficDirect: idle. motions={}, current='{}'. "
                        "RB+Right/n next, RB+Left/p prev, RB+A/r repeat",
                        motions_.size(), motions_[current_idx_].name);
    }
}

void State_TrafficDirect::start_play(int idx)
{
    if (motions_.empty()) return;

    // 环形下标 把任意整数 idx 收成合法的 [0, N)
    current_idx_ = (idx % (int)motions_.size() + (int)motions_.size()) % (int)motions_.size();
    phase_ = Phase::Playing;
    t0_ = (double)unitree::common::GetCurrentTimeMillisecond() * 1e-3;
    spdlog::info("TrafficDirect: play [{}] '{}'", current_idx_, motions_[current_idx_].name);
}

void State_TrafficDirect::repeat_current() 
{
    start_play(current_idx_);
}

void State_TrafficDirect::next_motion()
{
    if (motions_.empty()) return;
    start_play(current_idx_ + 1);
}

void State_TrafficDirect::prev_motion()
{
    if (motions_.empty()) return;
    start_play(current_idx_ - 1);
}

void State_TrafficDirect::handle_inputs()
{
    if (lowstate) {
        auto& joy = lowstate->joystick;
        if (joy.RB.pressed && joy.right.on_pressed) next_motion();
        if (joy.RB.pressed && joy.left.on_pressed)  prev_motion();
        if (joy.RB.pressed && joy.A.on_pressed)     repeat_current();
    }

    // 键盘：n / p / r（依赖 pre_run 里 keyboard->update）
    if (keyboard && keyboard->on_pressed) {
        const auto& k = keyboard->key();
        if (k == "n") next_motion();
        if (k == "p") prev_motion();
        if (k == "r") repeat_current();
    }
}


// 线性插帧
std::vector<float> State_TrafficDirect::sample_arm_q(float t) const
{
    const auto& clip = motions_[current_idx_];
    if (clip.frames.empty()) return hold_arm_q_;

    if (t <= 0.f) return clip.frames.front();

    if ( t >= clip.duration()) return clip.frames.back();

    // 把时间换成连续帧坐标
    // t =0.05, dt=0.02->f = 2.5 表示在第2帧和第3帧之间一半的位置
    float f = t / clip.dt;

    // 找到 f 对应的两个帧 i0(f=2), i1(f=3)
    // floor() 向下取整
    int i0 = std::min((int)std::floor(f), (int)clip.frames.size() - 1);
    int i1 = std::min(i0 + 1, (int)clip.frames.size() - 1);

    // 插值系数 a = 0.5 表示在第2帧和第3帧之间一半的位置
    float a = f - i0;

    std::vector<float> out(kArmDof);

    // 线性差值 LERP
    for (int j = 0; j < kArmDof; ++j)
    {
        out[j] = clip.frames[i0][j] * (1.f - a) + clip.frames[i1][j] * a;
    }
    return out;

}

void State_TrafficDirect::run()
{
    handle_inputs();

    std::vector<float> q = stand_q_;  // 腰和腿
    std::vector<float> arm = hold_arm_q_;

    if (phase_ == Phase::Playing && !motions_.empty())
    {
     double now = (double)unitree::common::GetCurrentTimeMillisecond() * 1e-3;
     float t = (float)(now - t0_);
     const float dur = motions_[current_idx_].duration();
     
     if(t >=dur){
        arm = motions_[current_idx_].frames.back();
        hold_arm_q_ = arm;
        phase_ = Phase::Idle;
        spdlog::info("TrafficDirect: play '{}' done", motions_[current_idx_].name);
     }else{
        arm = sample_arm_q(t);
     }
    }

    for (int i =0; i < kArmDof; ++i){
        q[kArmBegin + i] = arm[i];
    }

    for (int i = 0; i < kNumJoints; ++i){
        lowcmd->msg_.motor_cmd()[i].q() = q[i];
    }
}


