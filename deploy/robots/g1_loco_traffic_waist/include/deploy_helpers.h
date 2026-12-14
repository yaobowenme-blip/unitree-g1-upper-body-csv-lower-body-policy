#pragma once

#include "param.h"
#include <chrono>
#include <cmath>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace deploy_helpers {

inline constexpr int kNumJoints = 29;
inline constexpr int kLegJoints = 12;
inline constexpr int kWaistYaw = 12;
inline constexpr int kWaistRoll = 13;
inline constexpr int kWaistPitch = 14;
inline constexpr int kArmBegin = 15;
inline constexpr int kArmDof = 14;
inline constexpr float kStandVelThreshold = 0.05f;
inline constexpr float kDefaultSegmentDebounceS = 0.25f;
inline constexpr float kDefaultLegPostMaxS = 5.0f;

// Unitree G1 29-DoF SDK motor order (must match deploy.yaml joint_ids_map identity).
inline constexpr const char* kG1MotorNames[kNumJoints] = {
    "left_hip_pitch_joint",  "left_hip_roll_joint",  "left_hip_yaw_joint",
    "left_knee_joint",       "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint",      "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint",       "waist_roll_joint",     "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
};

struct LegSlotSpec
{
    const char* slot;
    const char* joint_name;
};

inline constexpr LegSlotSpec kLegSlots[kLegJoints] = {
    {"left_hip_pitch", "left_hip_pitch_joint"},
    {"left_hip_roll", "left_hip_roll_joint"},
    {"left_hip_yaw", "left_hip_yaw_joint"},
    {"left_knee", "left_knee_joint"},
    {"left_ankle_pitch", "left_ankle_pitch_joint"},
    {"left_ankle_roll", "left_ankle_roll_joint"},
    {"right_hip_pitch", "right_hip_pitch_joint"},
    {"right_hip_roll", "right_hip_roll_joint"},
    {"right_hip_yaw", "right_hip_yaw_joint"},
    {"right_knee", "right_knee_joint"},
    {"right_ankle_pitch", "right_ankle_pitch_joint"},
    {"right_ankle_roll", "right_ankle_roll_joint"},
};

struct LegJointDiag
{
    std::string slot;
    std::string joint_name;
    int motor_index = -1;
    int policy_action_index = -1;
    float kp = 0.f;
    float kd = 0.f;
    float effort_limit = 0.f;
    float default_q = 0.f;
    float action_scale = 0.f;
};

inline float g1_effort_limit_for_joint(const std::string& joint_name)
{
    if (joint_name.find("hip_pitch") != std::string::npos ||
        joint_name.find("hip_yaw") != std::string::npos) {
        return 88.f;
    }
    if (joint_name.find("hip_roll") != std::string::npos ||
        joint_name.find("knee") != std::string::npos) {
        return 139.f;
    }
    if (joint_name.find("ankle") != std::string::npos) {
        return 50.f;
    }
    return 0.f;
}

inline const char* kWaistJointOrderCsv =
    "12:waist_yaw:Z,13:waist_roll:X,14:waist_pitch:Y";

struct LoggingConfig
{
    bool enabled = true;
    bool write_meta = true;
    bool write_track = true;
    bool write_segmented_track = true;
    bool write_slim_track = true;
    bool write_waist_log = true;
    bool write_pelvis_log = true;
    bool write_torso_log = true;
    bool write_target_csv_hold = true;
    bool write_traffic_loco_debug = false;
    bool write_leg_log = true;
    bool write_action_motor_log = true;
    std::string torso_topic = "rt/torso_state";
    std::string torso_log_mode = "sim_only";
    float segment_debounce_s = kDefaultSegmentDebounceS;
    float leg_post_max_s = kDefaultLegPostMaxS;
    float step_dt = 0.02f;
};

inline LoggingConfig load_logging_config(const YAML::Node& fsm_cfg)
{
    LoggingConfig cfg;
    if (param::config["Logging"]) {
        const auto& g = param::config["Logging"];
        if (g["enabled"]) cfg.enabled = g["enabled"].as<bool>();
        if (g["write_meta"]) cfg.write_meta = g["write_meta"].as<bool>();
        if (g["write_track"]) cfg.write_track = g["write_track"].as<bool>();
        if (g["write_target_csv_hold"]) {
            cfg.write_target_csv_hold = g["write_target_csv_hold"].as<bool>();
        }
        if (g["write_traffic_loco_debug"]) {
            cfg.write_traffic_loco_debug = g["write_traffic_loco_debug"].as<bool>();
        }
        if (g["write_segmented_track"]) {
            cfg.write_segmented_track = g["write_segmented_track"].as<bool>();
        }
        if (g["write_slim_track"]) cfg.write_slim_track = g["write_slim_track"].as<bool>();
        if (g["write_waist_log"]) cfg.write_waist_log = g["write_waist_log"].as<bool>();
        if (g["write_pelvis_log"]) cfg.write_pelvis_log = g["write_pelvis_log"].as<bool>();
        if (g["write_torso_log"]) cfg.write_torso_log = g["write_torso_log"].as<bool>();
        if (g["torso_topic"]) cfg.torso_topic = g["torso_topic"].as<std::string>();
        if (g["torso_log_mode"]) cfg.torso_log_mode = g["torso_log_mode"].as<std::string>();
        if (g["segment_debounce_s"]) {
            cfg.segment_debounce_s = g["segment_debounce_s"].as<float>();
        }
        if (g["write_leg_log"]) cfg.write_leg_log = g["write_leg_log"].as<bool>();
        if (g["write_action_motor_log"]) {
            cfg.write_action_motor_log = g["write_action_motor_log"].as<bool>();
        }
        if (g["leg_post_max_s"]) cfg.leg_post_max_s = g["leg_post_max_s"].as<float>();
    }
    if (fsm_cfg["Logging"]) {
        const auto& s = fsm_cfg["Logging"];
        if (s["enabled"]) cfg.enabled = s["enabled"].as<bool>();
        if (s["write_meta"]) cfg.write_meta = s["write_meta"].as<bool>();
        if (s["write_track"]) cfg.write_track = s["write_track"].as<bool>();
        if (s["write_target_csv_hold"]) {
            cfg.write_target_csv_hold = s["write_target_csv_hold"].as<bool>();
        }
        if (s["write_traffic_loco_debug"]) {
            cfg.write_traffic_loco_debug = s["write_traffic_loco_debug"].as<bool>();
        }
        if (s["write_segmented_track"]) {
            cfg.write_segmented_track = s["write_segmented_track"].as<bool>();
        }
        if (s["write_slim_track"]) cfg.write_slim_track = s["write_slim_track"].as<bool>();
        if (s["write_waist_log"]) cfg.write_waist_log = s["write_waist_log"].as<bool>();
        if (s["write_pelvis_log"]) cfg.write_pelvis_log = s["write_pelvis_log"].as<bool>();
        if (s["write_torso_log"]) cfg.write_torso_log = s["write_torso_log"].as<bool>();
        if (s["torso_topic"]) cfg.torso_topic = s["torso_topic"].as<std::string>();
        if (s["torso_log_mode"]) cfg.torso_log_mode = s["torso_log_mode"].as<std::string>();
        if (s["segment_debounce_s"]) {
            cfg.segment_debounce_s = s["segment_debounce_s"].as<float>();
        }
        if (s["write_leg_log"]) cfg.write_leg_log = s["write_leg_log"].as<bool>();
        if (s["write_action_motor_log"]) {
            cfg.write_action_motor_log = s["write_action_motor_log"].as<bool>();
        }
        if (s["leg_post_max_s"]) cfg.leg_post_max_s = s["leg_post_max_s"].as<float>();
    }
    if (!cfg.write_segmented_track && cfg.write_track) {
        cfg.write_segmented_track = cfg.write_track;
    }
    return cfg;
}

inline std::filesystem::path resolve_path(const std::string& path)
{
    std::filesystem::path p(path);
    if (!p.is_absolute()) {
        p = param::proj_dir / p;
    }
    return p;
}

inline std::filesystem::path require_policy_onnx(const YAML::Node& cfg)
{
    if (!cfg["policy_onnx"]) {
        throw std::runtime_error("policy_onnx is required in FSM config");
    }
    auto p = resolve_path(cfg["policy_onnx"].as<std::string>());
    if (!std::filesystem::exists(p)) {
        throw std::runtime_error("policy_onnx not found: " + p.string());
    }
    return p;
}

inline std::filesystem::path require_deploy_params(const YAML::Node& cfg)
{
    if (!cfg["deploy_params"]) {
        throw std::runtime_error("deploy_params is required in FSM config");
    }
    auto p = resolve_path(cfg["deploy_params"].as<std::string>());
    if (!std::filesystem::exists(p)) {
        throw std::runtime_error("deploy_params not found: " + p.string());
    }
    return p;
}

inline std::string session_tag_from_policy(const std::filesystem::path& policy_onnx)
{
    return policy_onnx.stem().string();
}

inline std::string now_session_timestamp()
{
    const auto now = std::chrono::system_clock::now();
    const auto t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
    localtime_r(&t, &tm_buf);
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y-%m-%d_%H-%M-%S");
    return oss.str();
}

inline std::filesystem::path make_session_dir(
    const std::string& fsm_state,
    const std::string& tag)
{
    const auto dir = param::proj_dir / "logs"
        / (fsm_state + "_" + now_session_timestamp() + "_" + tag);
    std::filesystem::create_directories(dir);
    return dir;
}

inline void write_meta_file(
    const std::filesystem::path& session_dir,
    const std::string& fsm_state,
    const YAML::Node& fsm_cfg,
    const std::string& vel_cmd_source = "",
    const LoggingConfig* logging_cfg = nullptr,
    float step_dt = 0.02f)
{
    const auto meta_path = session_dir / "meta.csv";
    std::ofstream out(meta_path);
    out << "key,value\n";
    out << "fsm_state," << fsm_state << "\n";
    if (fsm_cfg["policy_onnx"]) {
        out << "policy_onnx," << resolve_path(fsm_cfg["policy_onnx"].as<std::string>()) << "\n";
    }
    if (fsm_cfg["deploy_params"]) {
        out << "deploy_params," << resolve_path(fsm_cfg["deploy_params"].as<std::string>()) << "\n";
    }
    if (!vel_cmd_source.empty()) {
        out << "vel_cmd_source," << vel_cmd_source << "\n";
    }
    if (fsm_cfg["motion_dt"]) {
        out << "motion_dt," << fsm_cfg["motion_dt"].as<float>() << "\n";
    }
    out << "step_dt," << step_dt << "\n";
    if (logging_cfg != nullptr) {
        out << "waist_joint_order," << kWaistJointOrderCsv << "\n";
        out << "torso_log_mode," << logging_cfg->torso_log_mode << "\n";
        out << "torso_topic," << logging_cfg->torso_topic << "\n";
        out << "segment_debounce_s," << logging_cfg->segment_debounce_s << "\n";
        if (logging_cfg->write_leg_log) {
            out << "write_leg_log,true\n";
            out << "leg_tau_cmd_mode,PD-only\n";
            out << "leg_post_max_s," << logging_cfg->leg_post_max_s << "\n";
        }
    }
    out << "note,act_vx_vy_not_on_lowstate_use_yaw_from_imu\n";
}

inline std::string sanitize_segment_token(const std::string& name)
{
    std::string out;
    out.reserve(name.size());
    for (char c : name) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) {
        return "unknown";
    }
    return out;
}

inline std::string segment_kind_from_phase(const std::string& phase)
{
    if (phase == "arm_playing") {
        return "gesture";
    }
    if (phase == "walk") {
        return "walk";
    }
    return "stand";
}

inline float vel_norm(float vx, float vy, float yaw)
{
    auto sq = [](float v) { return std::isnan(v) ? 0.f : v * v; };
    return std::sqrt(sq(vx) + sq(vy) + sq(yaw));
}

inline std::string loco_traffic_phase(
    bool arm_playing,
    float cmd_vx,
    float cmd_vy,
    float cmd_yaw,
    float act_vx,
    float act_vy,
    float act_yaw)
{
    if (arm_playing) {
        return "arm_playing";
    }
    if (vel_norm(cmd_vx, cmd_vy, cmd_yaw) > kStandVelThreshold) {
        return "walk";
    }
    if (vel_norm(act_vx, act_vy, act_yaw) > kStandVelThreshold) {
        return "arm_idle";
    }
    return "stand";
}

inline std::string arm_preview_phase(bool arm_playing)
{
    return arm_playing ? "arm_playing" : "arm_idle";
}

}  // namespace deploy_helpers
