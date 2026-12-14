#pragma once

#include "TorsoStateSubscriber.h"
#include "Types.h"
#include "deploy_helpers.h"
#include "isaaclab/envs/manager_based_rl_env.h"

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace log_collectors {

inline constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

struct WaistJointSample
{
    float q = kNaN;
    float q_des = kNaN;
    float qd = kNaN;
    float tau_est = kNaN;
    float tau_cmd = kNaN;
};

struct WaistSample
{
    WaistJointSample yaw;
    WaistJointSample roll;
    WaistJointSample pitch;
};

struct PelvisSample
{
    float quat_w = kNaN;
    float quat_x = kNaN;
    float quat_y = kNaN;
    float quat_z = kNaN;
    float roll = kNaN;
    float pitch = kNaN;
    float yaw = kNaN;
    float gyro_x = kNaN;
    float gyro_y = kNaN;
    float gyro_z = kNaN;
    bool valid = false;
};

struct TorsoSample
{
    float quat_w = kNaN;
    float quat_x = kNaN;
    float quat_y = kNaN;
    float quat_z = kNaN;
    float roll = kNaN;
    float pitch = kNaN;
    float yaw = kNaN;
    bool valid = false;
    std::string src;

    // 20260908添加，为了在sim中得到 torso的gyro
    float gyro_x = kNaN;
    float gyro_y = kNaN;
    float gyro_z = kNaN;

};

WaistSample read_waist_from_lowstate(const LowCmd_t& lowcmd, const LowState_t& lowstate);
PelvisSample read_pelvis_from_lowstate(const LowState_t& lowstate);
TorsoSample read_torso_from_subscriber(TorsoStateSubscriber* torso_sub);

inline std::vector<float> joint_targets_from_cmd(const LowCmd_t& lowcmd)
{
    std::vector<float> q(deploy_helpers::kNumJoints, kNaN);
    for (int j = 0; j < deploy_helpers::kNumJoints; ++j) {
        q[j] = lowcmd.msg_.motor_cmd()[j].q();
    }
    return q;
}

inline std::vector<float> joint_actuals_from_state(const LowState_t& lowstate)
{
    std::vector<float> q(deploy_helpers::kNumJoints, kNaN);
    for (int j = 0; j < deploy_helpers::kNumJoints; ++j) {
        q[j] = lowstate.msg_.motor_state()[j].q();
    }
    return q;
}

inline void read_actual_vel_from_imu(const LowState_t& lowstate, float& vx, float& vy, float& yaw)
{
    vx = kNaN;
    vy = kNaN;
    yaw = lowstate.msg_.imu_state().gyroscope()[2];
}

inline std::vector<float> read_velocity_cmd_from_env(isaaclab::ManagerBasedRLEnv* env)
{
    const auto terms = env->observation_manager->get_named_terms();
    const auto it = terms.find("velocity_commands");
    if (it != terms.end() && it->second.size() >= 3) {
        return it->second;
    }
    return {0.f, 0.f, 0.f};
}

inline std::string velocity_phase(float cmd_vx, float cmd_vy, float cmd_yaw)
{
    if (deploy_helpers::vel_norm(cmd_vx, cmd_vy, cmd_yaw) > deploy_helpers::kStandVelThreshold) {
        return "walk";
    }
    return "stand";
}

}  // namespace log_collectors
