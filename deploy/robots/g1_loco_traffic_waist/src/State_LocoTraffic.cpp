#include "State_LocoTraffic.h"
#include "log_collectors.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"

#include <cmath>
#include <spdlog/spdlog.h>

namespace {

std::vector<deploy_helpers::LegJointDiag> build_leg_mapping(isaaclab::ManagerBasedRLEnv* env)
{
    std::vector<deploy_helpers::LegJointDiag> out;
    const auto& ids = env->robot->data.joint_ids_map;
    const auto& kp = env->robot->data.joint_stiffness;
    const auto& kd = env->robot->data.joint_damping;
    const auto& q0 = env->robot->data.default_joint_pos;

    std::vector<int> action_joint_ids;
    std::vector<float> action_scale;
    const auto act_cfg = env->cfg["actions"]["JointPositionAction"];
    if (act_cfg && act_cfg["joint_ids"] && !act_cfg["joint_ids"].IsNull()) {
        action_joint_ids = act_cfg["joint_ids"].as<std::vector<int>>();
    }
    if (act_cfg && act_cfg["scale"] && !act_cfg["scale"].IsNull()) {
        action_scale = act_cfg["scale"].as<std::vector<float>>();
    }

    auto motor_of_map_index = [&](int map_index) -> int {
        if (map_index < 0 || map_index >= (int)ids.size()) {
            return -1;
        }
        return static_cast<int>(ids[map_index]);
    };

    for (const auto& spec : deploy_helpers::kLegSlots) {
        deploy_helpers::LegJointDiag j;
        j.slot = spec.slot;
        j.joint_name = spec.joint_name;
        j.effort_limit = deploy_helpers::g1_effort_limit_for_joint(j.joint_name);

        for (int m = 0; m < deploy_helpers::kNumJoints; ++m) {
            if (std::string(deploy_helpers::kG1MotorNames[m]) == j.joint_name) {
                j.motor_index = m;
                break;
            }
        }
        if (j.motor_index >= 0) {
            if (j.motor_index < (int)kp.size()) {
                j.kp = kp[j.motor_index];
            }
            if (j.motor_index < (int)kd.size()) {
                j.kd = kd[j.motor_index];
            }
            for (int i = 0; i < (int)ids.size(); ++i) {
                if (static_cast<int>(ids[i]) == j.motor_index && i < q0.size()) {
                    j.default_q = q0[i];
                    break;
                }
            }
        }
        for (int a = 0; a < (int)action_joint_ids.size(); ++a) {
            if (motor_of_map_index(action_joint_ids[a]) == j.motor_index) {
                j.policy_action_index = a;
                if (a < (int)action_scale.size()) {
                    j.action_scale = action_scale[a];
                }
                break;
            }
        }
        out.push_back(std::move(j));
    }
    return out;
}

}  // namespace

State_LocoTraffic::State_LocoTraffic(int state_mode, std::string state_string)
    : FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];
    // Defer onnx/env load to enter() so Passive/FixStand work before policy exists.
    vel_cmd_source_ = cfg["vel_cmd_source"] ? cfg["vel_cmd_source"].as<std::string>() : "xbox";
    log_cfg_ = deploy_helpers::load_logging_config(cfg);
    arm_player_.load_from_cfg(cfg, "LocoTraffic");

    registered_checks.emplace_back(
        std::make_pair(
            [&]() -> bool {
                return env && isaaclab::mdp::bad_orientation(env.get(), 1.0);
            },
            FSMStringMap.right.at("Passive")));
}

void State_LocoTraffic::ensure_policy_env()
{
    if (env) {
        return;
    }
    const auto cfg = param::config["FSM"][getStateString()];
    const auto policy_onnx = deploy_helpers::require_policy_onnx(cfg);
    const auto deploy_params = deploy_helpers::require_deploy_params(cfg);
    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile(deploy_params.string()),
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate));
    env->alg = std::make_unique<isaaclab::OrtRunner>(policy_onnx);
}

void State_LocoTraffic::enter()
{
    last_logged_step_ = 0;
    step_id_ = 0;
    pending_snapshot_ = {};
    prev_arm_playing_ = false;
    torso_sub_.reset();

    ensure_policy_env();

    const auto cfg = param::config["FSM"][getStateString()];
    const auto policy_onnx = deploy_helpers::require_policy_onnx(cfg);

    if (log_cfg_.enabled) {
        session_dir_ = deploy_helpers::make_session_dir(
            getStateString(),
            deploy_helpers::session_tag_from_policy(policy_onnx));
        if (log_cfg_.write_meta) {
            log_cfg_.step_dt = static_cast<float>(env->step_dt);
            deploy_helpers::write_meta_file(
                session_dir_, getStateString(), cfg, vel_cmd_source_, &log_cfg_, log_cfg_.step_dt);
        }
        segment_logger_.set_leg_mapping(build_leg_mapping(env.get()));
        {
            std::vector<int> action_motor_ids;
            const auto& ids = env->robot->data.joint_ids_map;
            const auto act_cfg = env->cfg["actions"]["JointPositionAction"];
            if (act_cfg && act_cfg["joint_ids"] && !act_cfg["joint_ids"].IsNull()) {
                const auto map_ids = act_cfg["joint_ids"].as<std::vector<int>>();
                action_motor_ids.reserve(map_ids.size());
                for (int map_i : map_ids) {
                    if (map_i >= 0 && map_i < (int)ids.size()) {
                        action_motor_ids.push_back(static_cast<int>(ids[map_i]));
                    } else {
                        action_motor_ids.push_back(-1);
                    }
                }
            }
            segment_logger_.set_action_motor_ids(std::move(action_motor_ids));
        }
        segment_logger_.open(session_dir_, log_cfg_);
        torso_sub_ = std::make_unique<TorsoStateSubscriber>(log_cfg_.torso_topic);

        if (log_cfg_.write_traffic_loco_debug) {
            debug_logger_.open(session_dir_,
                               env->observation_manager->term_names(),
                               "loco_traffic_debug");
        }
    }

    // 20260908 验证 waist pitch 的力矩方向
    tau_test_phase_ = TauSignTestPhase::WaitSettle;
    settle_ok_ms_ = 0;
    phase_ms_ = 0;
    tau_test_cmd_ = 0.f;
    // ================结束=======================


    // =======20260909 pitch P-feedback reset (每次进入 LocoTraffic 重新采 ref)=======
    torso_fb_phase_ = TorsoPitchFbPhase::WaitCaptureRef;
    torso_ref_locked_ = false;
    torso_pitch_ref_ = 0.f;
    torso_ref_settle_ms_ = 0;
    torso_ref_count_ = 0;
    torso_ref_sum_ = 0.0;
    torso_fb_ramp_ms_ = 0;
    torso_fb_ramp_ = 0.f;
    torso_pitch_meas_ = 0.f;
    torso_pitch_err_ = 0.f;
    torso_tau_raw_ = 0.f;
    torso_tau_fb_ = 0.f;
    waist_pitch_tau_ff_ = 0.f;
    // =======20260909 pitch P-feedback reset (每次进入 LocoTraffic 重新采 ref) 结束=======

    for (int i = 0; i < (int)env->robot->data.joint_stiffness.size(); ++i) {
        auto& m = lowcmd->msg_.motor_cmd()[i];
        m.kp() = env->robot->data.joint_stiffness[i];
        m.kd() = env->robot->data.joint_damping[i];
        m.dq() = 0;
        m.tau() = 0;
    }
    // Safety: explicit waist_pitch tau clear
    lowcmd->msg_.motor_cmd()[kWaistPitchMotor].tau() = 0.f;

    auto fix_kp = param::config["FSM"]["FixStand"]["kp"].as<std::vector<float>>();
    auto fix_kd = param::config["FSM"]["FixStand"]["kd"].as<std::vector<float>>();
    std::vector<float> arm_kp;
    std::vector<float> arm_kd;
    for (int id : arm_player_.arm_joint_ids()) {
        arm_kp.push_back(fix_kp[id]);
        arm_kd.push_back(fix_kd[id]);
    }
    arm_player_.apply_gains(*lowcmd, arm_kp, arm_kd);

    const auto& q0 = env->robot->data.default_joint_pos;
    std::vector<float> default_arm;
    for (int id : arm_player_.arm_joint_ids()) {
        default_arm.push_back(q0[id]);
    }
    arm_player_.reset(default_arm);

    env->robot->update();
    policy_thread_running = true;
    policy_thread = std::thread([this] {
        using clock = std::chrono::high_resolution_clock;
        const std::chrono::duration<double> desiredDuration(env->step_dt);
        const auto dt = std::chrono::duration_cast<clock::duration>(desiredDuration);
        auto sleepTill = clock::now() + dt;
        env->reset();
        while (policy_thread_running) {
            env->step();
            capture_policy_snapshot();
            std::this_thread::sleep_until(sleepTill);
            sleepTill += dt;
        }
    });
}

void State_LocoTraffic::exit()
{
    // Safety: clear waist_pitch feedforward residual before leaving FSM state
    waist_pitch_tau_ff_ = 0.f;
    if (lowcmd) {
        lowcmd->msg_.motor_cmd()[kWaistPitchMotor].tau() = 0.f;
    }

    policy_thread_running = false;
    if (policy_thread.joinable()) {
        policy_thread.join();
    }
    segment_logger_.close();
    debug_logger_.close();
    torso_sub_.reset();
}

void State_LocoTraffic::capture_policy_snapshot()
{
    TrafficLocoLogSnapshot snapshot;
    snapshot.step_id = env->episode_length;
    snapshot.obs_terms = env->observation_manager->get_named_terms();
    snapshot.policy_raw = env->action_manager->raw_actions();
    snapshot.policy_processed = env->action_manager->processed_actions();

    std::lock_guard<std::mutex> lock(log_mtx_);
    pending_snapshot_.step_id = snapshot.step_id;
    pending_snapshot_.obs_terms = std::move(snapshot.obs_terms);
    pending_snapshot_.policy_raw = std::move(snapshot.policy_raw);
    pending_snapshot_.policy_processed = std::move(snapshot.policy_processed);
}

void State_LocoTraffic::maybe_log_row()
{
    if (!segment_logger_.is_open() && !debug_logger_.is_open()) {
        return;
    }
    if (!lowstate) {
        return;
    }

    float cmd_vx = 0.f;
    float cmd_vy = 0.f;
    float cmd_yaw = 0.f;
    const auto cmd = log_collectors::read_velocity_cmd_from_env(env.get());
    cmd_vx = cmd[0];
    cmd_vy = cmd[1];
    cmd_yaw = cmd[2];

    float act_vx = log_collectors::kNaN;
    float act_vy = log_collectors::kNaN;
    float act_yaw = log_collectors::kNaN;

    std::vector<float> target_q;
    std::vector<float> actual_q;
    std::vector<float> target_csv_q;
    const bool playing = arm_player_.is_playing();
    const bool arm_play_started = playing && !prev_arm_playing_;
    const bool arm_play_ended = !playing && prev_arm_playing_;
    const int motion_id = playing ? arm_player_.current_motion_id() : -1;
    const std::string motion_name = playing ? arm_player_.current_motion_name() : "";
    const int motion_frame = arm_player_.current_motion_frame();
    const float motion_t = arm_player_.current_motion_t();
    if (playing) {
        target_csv_q = arm_player_.current_csv_hold_q();
    }

    {
        std::lock_guard<std::mutex> state_lock(lowstate->mutex_);
        log_collectors::read_actual_vel_from_imu(*lowstate, act_vx, act_vy, act_yaw);
        target_q = log_collectors::joint_targets_from_cmd(*lowcmd);
        actual_q = log_collectors::joint_actuals_from_state(*lowstate);
    }

    const std::string phase = deploy_helpers::loco_traffic_phase(
        playing, cmd_vx, cmd_vy, cmd_yaw, act_vx, act_vy, act_yaw);

    if (segment_logger_.is_open()) {
        segment_logger_.on_control_step(
            playing, arm_play_started, arm_play_ended, phase, motion_name);

        DeployLogRow row;
        row.step_id = ++step_id_;
        row.fsm_state = getStateString();
        row.phase = phase;
        row.motion_id = motion_id;
        row.motion_name = motion_name;
        row.motion_frame = motion_frame;
        row.motion_t = motion_t;
        row.vel_cmd_source = vel_cmd_source_;
        row.cmd_vx = cmd_vx;
        row.cmd_vy = cmd_vy;
        row.cmd_yaw = cmd_yaw;
        row.act_vx = act_vx;
        row.act_vy = act_vy;
        row.act_yaw = act_yaw;
        row.target_q = std::move(target_q);
        row.actual_q = std::move(actual_q);
        row.target_csv_q = std::move(target_csv_q);
        {
            std::lock_guard<std::mutex> lock(log_mtx_);
            row.policy_step_id = pending_snapshot_.step_id;
            row.policy_raw = pending_snapshot_.policy_raw;
            row.policy_processed = pending_snapshot_.policy_processed;
        }

        // 20260908: waist pitch tau sign test logging
        row.test_phase =
            tau_test_phase_ == TauSignTestPhase::WaitSettle ? "wait_settle" :
            tau_test_phase_ == TauSignTestPhase::Baseline   ? "baseline" :
            tau_test_phase_ == TauSignTestPhase::Pulse      ? "pulse" :
            tau_test_phase_ == TauSignTestPhase::Recovery   ? "recovery" : "done";
        row.tau_test = tau_test_cmd_;

        // 20260909 pitch P-feedback logging
        row.theta_ref = torso_pitch_ref_;
        row.theta_err = torso_pitch_err_;
        row.tau_raw = torso_tau_raw_;
        row.tau_fb = torso_tau_fb_;
        row.fb_enable = (torso_fb_enable_ && torso_ref_locked_) ? torso_fb_ramp_ : 0.f;
        row.waist_pitch_tau_ff = waist_pitch_tau_ff_;
        segment_logger_.write_row(row, *lowcmd, *lowstate, torso_sub_.get());
    }

    prev_arm_playing_ = playing;

    if (debug_logger_.is_open()) {
        TrafficLocoLogSnapshot snapshot;
        {
            std::lock_guard<std::mutex> lock(log_mtx_);
            if (pending_snapshot_.step_id > last_logged_step_) {
                snapshot = pending_snapshot_;
                last_logged_step_ = pending_snapshot_.step_id;
            }
        }
        snapshot.fsm_state = getStateString();
        snapshot.arm_phase = arm_player_.arm_phase();
        snapshot.arm_motion_name = arm_player_.current_motion_name();
        debug_logger_.write_row(snapshot, *lowcmd, *lowstate);
    }
}

void State_LocoTraffic::run()
{
    const auto q_des = env->action_manager->processed_actions();
    const auto& ids = env->robot->data.joint_ids_map;
    const auto& q0 = env->robot->data.default_joint_pos;

    for (int i = 0; i < (int)ids.size(); ++i) {
        lowcmd->msg_.motor_cmd()[(int)ids[i]].q() = q0[i];
    }
    for (int i = 0; i < (int)q_des.size(); ++i) {
        lowcmd->msg_.motor_cmd()[(int)ids[i]].q() = q_des[i];
    }

    arm_player_.update();
    arm_player_.apply_to_cmd(*lowcmd);

    // 20260908 验证 waist pitch 的力矩方向
     // ===== 临时：waist_pitch additive torque 开环符号验证 =====
    //  float torso_gyro_y = 0.f;
    //  bool gyro_ok = false;
    //  float waist_pitch_qd = 0.f;
    //  if (lowstate) {
    //      std::lock_guard<std::mutex> lk(lowstate->mutex_);
    //      waist_pitch_qd = lowstate->msg_.motor_state()[kWaistPitchMotor].dq();
    //  }
    //  if (torso_sub_ && torso_sub_->is_available()) {
    //      unitree_hg::msg::dds_::IMUState_ msg;
    //      torso_sub_->copy_latest(msg);
    //      torso_gyro_y = msg.gyroscope()[1];
    //      gyro_ok = true;
    //  }
    //  tau_test_cmd_ = 0.f;
    //  if (tau_sign_test_enable_) {
    //      switch (tau_test_phase_) {
    //      case TauSignTestPhase::WaitSettle: {
    //          const bool settled =
    //              gyro_ok &&
    //              std::fabs(torso_gyro_y) < kGyroYTh &&
    //              std::fabs(waist_pitch_qd) < kWaistQdTh;
    //          settle_ok_ms_ = settled ? (settle_ok_ms_ + 1) : 0;
    //          if (settle_ok_ms_ >= kSettleNeedMs) {
    //              tau_test_phase_ = TauSignTestPhase::Baseline;
    //              phase_ms_ = 0;
    //          }
    //          break;
    //      }
    //      case TauSignTestPhase::Baseline:
    //          if (++phase_ms_ >= kBaselineMs) {
    //              tau_test_phase_ = TauSignTestPhase::Pulse;
    //              phase_ms_ = 0;
    //          }
    //          break;
    //      case TauSignTestPhase::Pulse:
    //          tau_test_cmd_ = kTauPulseNm;  // 第一轮只用 +0.5；负脉冲另一次实验改成 -0.5
    //          if (++phase_ms_ >= kPulseMs) {
    //              tau_test_phase_ = TauSignTestPhase::Recovery;
    //              phase_ms_ = 0;
    //          }
    //          break;
    //      case TauSignTestPhase::Recovery:
    //          if (++phase_ms_ >= kRecoveryMs) {
    //              tau_test_phase_ = TauSignTestPhase::Done;
    //              phase_ms_ = 0;
    //          }
    //          break;
    //      case TauSignTestPhase::Done:
    //          break;
    //      }
    //  }
    //  // 每拍显式赋值，禁止 +=
    //  lowcmd->msg_.motor_cmd()[kWaistPitchMotor].tau() = tau_test_cmd_;
     // ===== 临时结束 =====
    // ===== 20260909 pitch-only torso orientation P feedback (v1) =====
    float torso_gyro_y = 0.f;
    float torso_pitch = 0.f;
    bool torso_ok = false;
    float waist_pitch_qd = 0.f;

    if (lowstate) {
        std::lock_guard<std::mutex> lk(lowstate->mutex_);
        waist_pitch_qd = lowstate->msg_.motor_state()[kWaistPitchMotor].dq();
    }
    if (torso_sub_ && torso_sub_->is_available()) {
        unitree_hg::msg::dds_::IMUState_ msg;
        torso_sub_->copy_latest(msg);
        torso_gyro_y = msg.gyroscope()[1];
        torso_pitch = msg.rpy()[1];   // torso_pitch
        torso_ok = true;
    }

    // 默认本拍写 0；无有效 torso / 未 enable / 未锁定 ref 时都保持 0
    torso_pitch_meas_ = torso_ok ? torso_pitch : 0.f;
    torso_pitch_err_ = 0.f;
    torso_tau_raw_ = 0.f;
    torso_tau_fb_ = 0.f;

    if (torso_fb_enable_ && torso_ok) {
        // 复用符号测试同一套 settle 条件（gyro_y + waist_pitch_qd）
        const bool settled =
            std::fabs(torso_gyro_y) < kTorsoGyroYTh &&
            std::fabs(waist_pitch_qd) < kTorsoWaistQdTh;    

        switch (torso_fb_phase_) {
        case TorsoPitchFbPhase::WaitCaptureRef: {
            if (settled) {
                ++torso_ref_settle_ms_;
                torso_ref_sum_ += static_cast<double>(torso_pitch);
                ++torso_ref_count_;
                if (torso_ref_settle_ms_ >= kTorsoSettleNeedMs) {  // 0.5 s
                    // 连续稳定 0.5 s 期间的平均值 → 锁定为本 run 的 reference
                    torso_pitch_ref_ =
                        static_cast<float>(torso_ref_sum_ / static_cast<double>(torso_ref_count_));
                    torso_ref_locked_ = true;
                    torso_fb_ramp_ms_ = 0;
                    torso_fb_ramp_ = 0.f;
                    torso_fb_phase_ = TorsoPitchFbPhase::RampEnable;
                    spdlog::info(
                        "开启 feedback: torso pitch P-fb ramp start, theta_ref={:.4f} rad",
                        torso_pitch_ref_);
                }
            } else {
                // 断开稳定窗：清零累计，重新等
                torso_ref_settle_ms_ = 0;
                torso_ref_count_ = 0;
                torso_ref_sum_ = 0.0;
            }
            // 开启前：tau 保持 0（上面已清）
            break;
        }
        case TorsoPitchFbPhase::RampEnable:
        case TorsoPitchFbPhase::Active: {
            if (torso_fb_phase_ == TorsoPitchFbPhase::RampEnable) {
                if (torso_fb_ramp_ms_ < kTorsoRampMs) {
                    ++torso_fb_ramp_ms_;
                }
                torso_fb_ramp_ = static_cast<float>(torso_fb_ramp_ms_) /
                                static_cast<float>(kTorsoRampMs);
                if (torso_fb_ramp_ms_ >= kTorsoRampMs) {
                    torso_fb_ramp_ = 1.f;
                    torso_fb_phase_ = TorsoPitchFbPhase::Active;
                }
            } else {
                torso_fb_ramp_ = 1.f;
            }

            torso_pitch_err_ = torso_pitch_ref_ - torso_pitch;
            torso_tau_raw_ = kTorsoKp * torso_pitch_err_ - kTorsoKd * torso_gyro_y;  // ω_ref=0

            // 独立限幅 ±0.5，再乘 ramp
            float clipped = torso_tau_raw_;
            if (clipped >  kTorsoTauLim) clipped =  kTorsoTauLim;
            if (clipped < -kTorsoTauLim) clipped = -kTorsoTauLim;
            torso_tau_fb_ = clipped * torso_fb_ramp_;
            break;
        }
        }
    } else {
        // torso subscriber 超时/无数据，或总开关关：torque 自动回 0
        // ref 已锁定则保留 locked 值，方便数据恢复后继续；也可按需重置 phase
        torso_fb_ramp_ = 0.f;
    }
    // NOTE: torso_fb does NOT write motor tau here when disabled.
    // Experiment requires torso_fb_enable_=false so tau_fb stays 0.
    // ===== 20260909 pitch-only torso orientation P feedback (v1) 结束 =====

    // ===== 20260909 gesture1 waist_pitch open-loop feedforward =====
    // Reuse arm_player_ playback clock (current_motion_t), not a separate wall timer.
    waist_pitch_tau_ff_ = 0.f;
    const bool arm_playing = arm_player_.is_playing();
    const std::string motion_name = arm_player_.current_motion_name();
    const bool is_gesture1 =
        gesture1_ff_enable_ &&
        arm_playing &&
        motion_name.find("gesture1") != std::string::npos;

    if (is_gesture1) {
        const float motion_t = arm_player_.current_motion_t();
        auto min_jerk_s = [](float u) -> float {
            if (u <= 0.f) {
                return 0.f;
            }
            if (u >= 1.f) {
                return 1.f;
            }
            const float u2 = u * u;
            const float u3 = u2 * u;
            const float u4 = u3 * u;
            const float u5 = u4 * u;
            return 10.f * u3 - 15.f * u4 + 6.f * u5;
        };

        if (!std::isfinite(motion_t) || motion_t < 0.f) {
            waist_pitch_tau_ff_ = 0.f;
        } else if (motion_t < kGesture1FfUpS) {
            // 0 ~ 0.8 s: 0 → -A
            waist_pitch_tau_ff_ =
                -kGesture1FfAmpNm * min_jerk_s(motion_t / kGesture1FfUpS);
        } else if (motion_t < kGesture1FfHoldEndS) {
            // 0.8 ~ 1.3 s: hold -A
            waist_pitch_tau_ff_ = -kGesture1FfAmpNm;
        } else if (motion_t < kGesture1FfDownEndS) {
            // 1.3 ~ 2.1 s: -A → 0
            const float u = (motion_t - kGesture1FfHoldEndS) / kGesture1FfDownS;
            waist_pitch_tau_ff_ = -kGesture1FfAmpNm * (1.f - min_jerk_s(u));
        } else {
            // after gesture1 profile window (still playing last frames): 0
            waist_pitch_tau_ff_ = 0.f;
        }
    }
    // stand / arm_idle / walk / other gesture / not playing → already 0

    // Exclusive write: this experiment keeps torso_fb_enable_=false.
    // If FB is re-enabled later, it takes over and FF must not be blended in.
    const float tau_cmd =
        torso_fb_enable_ ? torso_tau_fb_ : waist_pitch_tau_ff_;
    lowcmd->msg_.motor_cmd()[kWaistPitchMotor].tau() = tau_cmd;
    // ===== gesture1 waist_pitch feedforward 结束 =====

    maybe_log_row();
}
