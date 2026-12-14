#include "log_collectors.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

constexpr int kWaistMotorIds[3] = {12, 13, 14};
constexpr const char* kWaistNames[3] = {"waist_yaw", "waist_roll", "waist_pitch"};

}  // namespace

namespace log_collectors {

WaistSample read_waist_from_lowstate(const LowCmd_t& lowcmd, const LowState_t& lowstate)
{
    WaistSample out{};
    const auto& cmd_msg = lowcmd.msg_;
    const auto& state_msg = lowstate.msg_;
    WaistJointSample* joints[3] = {&out.yaw, &out.roll, &out.pitch};
    for (int i = 0; i < 3; ++i) {
        const int j = kWaistMotorIds[i];
        auto& s = *joints[i];
        s.q = state_msg.motor_state()[j].q();
        s.q_des = cmd_msg.motor_cmd()[j].q();
        s.qd = state_msg.motor_state()[j].dq();
        s.tau_est = state_msg.motor_state()[j].tau_est();
        s.tau_cmd = cmd_msg.motor_cmd()[j].tau();
    }
    return out;
}

PelvisSample read_pelvis_from_lowstate(const LowState_t& lowstate)
{
    PelvisSample out{};
    const auto& imu = lowstate.msg_.imu_state();
    out.quat_w = imu.quaternion()[0];
    out.quat_x = imu.quaternion()[1];
    out.quat_y = imu.quaternion()[2];
    out.quat_z = imu.quaternion()[3];
    out.roll = imu.rpy()[0];
    out.pitch = imu.rpy()[1];
    out.yaw = imu.rpy()[2];
    out.gyro_x = imu.gyroscope()[0];
    out.gyro_y = imu.gyroscope()[1];
    out.gyro_z = imu.gyroscope()[2];
    out.valid = true;
    return out;
}

TorsoSample read_torso_from_subscriber(TorsoStateSubscriber* torso_sub)
{
    TorsoSample out{};
    if (torso_sub == nullptr || !torso_sub->is_available()) {
        return out;
    }
    unitree_hg::msg::dds_::IMUState_ msg;
    torso_sub->copy_latest(msg);
    out.quat_w = msg.quaternion()[0];
    out.quat_x = msg.quaternion()[1];
    out.quat_y = msg.quaternion()[2];
    out.quat_z = msg.quaternion()[3];
    out.roll = msg.rpy()[0];
    out.pitch = msg.rpy()[1];
    out.yaw = msg.rpy()[2];
    out.valid = true;
    // out.src = "sim_xquat";

    // 20260908添加，为了在sim中得到 torso的gyro
    out.gyro_x = msg.gyroscope()[0];
    out.gyro_y = msg.gyroscope()[1];
    out.gyro_z = msg.gyroscope()[2];
    out.src = "sim_torso_imu";
    return out;
}

}  // namespace log_collectors
