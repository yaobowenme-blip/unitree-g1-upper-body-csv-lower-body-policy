#pragma once

#include "ArmMotionPlayer.h"
#include "DeploySegmentLogger.h"
#include "FSM/FSMState.h"
#include "TorsoStateSubscriber.h"
#include "TrafficLocoLogger.h"
#include "deploy_helpers.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include "isaaclab/envs/mdp/terminations.h"

#include <memory>
#include <mutex>
#include <string>
#include <thread>

class State_LocoTraffic : public FSMState
{
public:
    State_LocoTraffic(int state_mode, std::string state_string);

    void enter() override;
    void run() override;
    void exit() override;

private:
    void capture_policy_snapshot();
    void maybe_log_row();
    void ensure_policy_env();

    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env;
    std::thread policy_thread;
    bool policy_thread_running = false;

    ArmMotionPlayer arm_player_;
    DeploySegmentLogger segment_logger_;
    TrafficLocoLogger debug_logger_;
    std::unique_ptr<TorsoStateSubscriber> torso_sub_;
    deploy_helpers::LoggingConfig log_cfg_;
    std::filesystem::path session_dir_;
    std::string vel_cmd_source_;
    std::mutex log_mtx_;
    TrafficLocoLogSnapshot pending_snapshot_;
    long last_logged_step_ = 0;
    long step_id_ = 0;
    bool prev_arm_playing_ = false;


    // =======================20260908 验证 waist pitch 的力矩方向============================
    enum class TauSignTestPhase {
        WaitSettle = 0,
        Baseline,
        Pulse,
        Recovery,
        Done
    };
    TauSignTestPhase tau_test_phase_ = TauSignTestPhase::WaitSettle;
    int settle_ok_ms_ = 0;      // 连续满足稳定条件的毫秒计数
    int phase_ms_ = 0;          // 当前子阶段已持续毫秒
    float tau_test_cmd_ = 0.f;  // 本拍要写的 tau（日志用）
    bool tau_sign_test_enable_ = false;  // 测完改 false
    // 可调参数
    static constexpr int kWaistPitchMotor = 14;  // 或 deploy_helpers::kWaistPitch
    static constexpr float kTauPulseNm = 0.f;   // 第一轮只做 +0.5；负脉冲另开一次 run
    static constexpr int kSettleNeedMs = 500;
    static constexpr int kBaselineMs = 800;      // 0.5~1 s
    static constexpr int kPulseMs = 150;         // 0.1~0.2 s
    static constexpr int kRecoveryMs = 1000;
    static constexpr float kGyroYTh = 0.05f;     // rad/s，按日志再调
    static constexpr float kWaistQdTh = 0.05f;   // rad/s   

    // =======================20260908 验证 waist pitch 的力矩方向 结束============================


    // ===== 20260909 pitch-only torso orientation P feedback (v1) =====
    enum class TorsoPitchFbPhase {
        WaitCaptureRef = 0,  // 解除悬挂后等稳，并在连续稳定窗内累加 pitch
        RampEnable,          // ref 已锁定，0→1 ramp
        Active               // ramp=1，持续反馈
    };
    TorsoPitchFbPhase torso_fb_phase_ = TorsoPitchFbPhase::WaitCaptureRef;

    bool torso_fb_enable_ = false;   // 总开关；关掉则永远 tau=0
    bool torso_ref_locked_ = false;
    float torso_pitch_ref_ = 0.f;

    // 连续稳定窗内求平均
    int torso_ref_settle_ms_ = 0;
    int torso_ref_count_ = 0;
    double torso_ref_sum_ = 0.0;

    // ramp / 本拍日志量
    int torso_fb_ramp_ms_ = 0;
    float torso_fb_ramp_ = 0.f;     // 0..1
    float torso_pitch_meas_ = 0.f;
    float torso_pitch_err_ = 0.f;
    float torso_tau_raw_ = 0.f;
    float torso_tau_fb_ = 0.f;

    // 可调参数（与符号测试共用 kWaistPitchMotor / kGyroYTh / kWaistQdTh / kSettleNeedMs 即可）
    static constexpr float kTorsoKp = 5.0f;          // Nm/rad
    static constexpr float kTorsoKd = 0.5f;   // Nm/(rad/s)
    static constexpr float kTorsoTauLim = 1.0f;      // ±Nm
    static constexpr int   kTorsoRampMs = 200;       // 0.2 s @ 1kHz
    static constexpr int kTorsoSettleNeedMs = 500;
    static constexpr float kTorsoGyroYTh = 0.05f;
    static constexpr float kTorsoWaistQdTh = 0.05f;
    // =====20260909 pitch-only torso orientation P feedback (v1) 结束 =====

    // ===== 20260909 gesture1 waist_pitch open-loop feedforward =====
    // Uses arm_player_ motion_t / name; exclusive with torso_fb (fb must stay false).
    bool gesture1_ff_enable_ = false;  // 暂时关闭；需要时改 true
    float waist_pitch_tau_ff_ = 0.f;
    static constexpr float kGesture1FfAmpNm = 1.0f;       // A
    static constexpr float kGesture1FfUpS = 0.8f;         // default → key
    static constexpr float kGesture1FfHoldEndS = 1.3f;    // 0.8 + 0.5 hold
    static constexpr float kGesture1FfDownEndS = 2.1f;    // 1.3 + 0.8 return
    static constexpr float kGesture1FfDownS = 0.8f;
    // ===== gesture1 waist_pitch feedforward 结束 =====
};

REGISTER_FSM(State_LocoTraffic)
