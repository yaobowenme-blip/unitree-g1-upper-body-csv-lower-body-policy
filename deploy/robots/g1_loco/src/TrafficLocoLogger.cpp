#include "TrafficLocoLogger.h"

#include <chrono>
#include <iomanip>
#include <sstream>
#include <spdlog/spdlog.h>
#include <stdexcept>

namespace {

std::string timestamp_string()
{
    const auto now = std::chrono::system_clock::now();
    const auto t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
    localtime_r(&t, &tm_buf);
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    return oss.str();
}

double timestamp_seconds()
{
    using clock = std::chrono::system_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

std::string leg_cmd_header()
{
    std::ostringstream oss;
    for (int j = 0; j < TrafficLocoLogger::kLegJoints; ++j) {
        if (j) oss << ',';
        oss << "cmd_j" << j << "_q,cmd_j" << j << "_dq,cmd_j" << j
            << "_tau,cmd_j" << j << "_kp,cmd_j" << j << "_kd";
    }
    return oss.str();
}

std::string leg_state_header()
{
    std::ostringstream oss;
    for (int j = 0; j < TrafficLocoLogger::kLegJoints; ++j) {
        if (j) oss << ',';
        oss << "state_j" << j << "_q,state_j" << j << "_dq,state_j" << j
            << "_ddq,state_j" << j << "_tau_est";
    }
    return oss.str();
}

std::string arm_cmd_header()
{
    std::ostringstream oss;
    for (int i = 0; i < TrafficLocoLogger::kArmDof; ++i) {
        const int j = TrafficLocoLogger::kArmBegin + i;
        if (i) oss << ',';
        oss << "cmd_j" << j << "_q,cmd_j" << j << "_dq,cmd_j" << j
            << "_tau,cmd_j" << j << "_kp,cmd_j" << j << "_kd";
    }
    return oss.str();
}

std::string arm_state_header()
{
    std::ostringstream oss;
    for (int i = 0; i < TrafficLocoLogger::kArmDof; ++i) {
        const int j = TrafficLocoLogger::kArmBegin + i;
        if (i) oss << ',';
        oss << "state_j" << j << "_q,state_j" << j << "_dq,state_j" << j
            << "_ddq,state_j" << j << "_tau_est";
    }
    return oss.str();
}

void append_leg_cmd(std::ostream& row, const LowCmd_t& lowcmd, bool& first)
{
    const auto& cmd_msg = lowcmd.msg_;
    for (int j = 0; j < TrafficLocoLogger::kLegJoints; ++j) {
        const auto& m = cmd_msg.motor_cmd()[j];
        TrafficLocoLogger::append_csv_float(row, m.q(), first);
        TrafficLocoLogger::append_csv_float(row, m.dq(), first);
        TrafficLocoLogger::append_csv_float(row, m.tau(), first);
        TrafficLocoLogger::append_csv_float(row, m.kp(), first);
        TrafficLocoLogger::append_csv_float(row, m.kd(), first);
    }
}

void append_leg_state(std::ostream& row, const LowState_t& lowstate, bool& first)
{
    const auto& state_msg = lowstate.msg_;
    for (int j = 0; j < TrafficLocoLogger::kLegJoints; ++j) {
        const auto& m = state_msg.motor_state()[j];
        TrafficLocoLogger::append_csv_float(row, m.q(), first);
        TrafficLocoLogger::append_csv_float(row, m.dq(), first);
        TrafficLocoLogger::append_csv_float(row, m.ddq(), first);
        TrafficLocoLogger::append_csv_float(row, m.tau_est(), first);
    }
}

void append_arm_cmd(std::ostream& row, const LowCmd_t& lowcmd, bool& first)
{
    const auto& cmd_msg = lowcmd.msg_;
    for (int j = TrafficLocoLogger::kArmBegin; j < TrafficLocoLogger::kArmBegin + TrafficLocoLogger::kArmDof; ++j) {
        const auto& m = cmd_msg.motor_cmd()[j];
        TrafficLocoLogger::append_csv_float(row, m.q(), first);
        TrafficLocoLogger::append_csv_float(row, m.dq(), first);
        TrafficLocoLogger::append_csv_float(row, m.tau(), first);
        TrafficLocoLogger::append_csv_float(row, m.kp(), first);
        TrafficLocoLogger::append_csv_float(row, m.kd(), first);
    }
}

void append_arm_state(std::ostream& row, const LowState_t& lowstate, bool& first)
{
    const auto& state_msg = lowstate.msg_;
    for (int j = TrafficLocoLogger::kArmBegin; j < TrafficLocoLogger::kArmBegin + TrafficLocoLogger::kArmDof; ++j) {
        const auto& m = state_msg.motor_state()[j];
        TrafficLocoLogger::append_csv_float(row, m.q(), first);
        TrafficLocoLogger::append_csv_float(row, m.dq(), first);
        TrafficLocoLogger::append_csv_float(row, m.ddq(), first);
        TrafficLocoLogger::append_csv_float(row, m.tau_est(), first);
    }
}

}  // namespace

void TrafficLocoLogger::append_csv_value(std::ostream& os, const std::string& value, bool& first)
{
    if (!first) {
        os << ',';
    }
    first = false;
    os << '"';
    for (char c : value) {
        if (c == '"') {
            os << "\"\"";
        } else {
            os << c;
        }
    }
    os << '"';
}

void TrafficLocoLogger::append_csv_float(std::ostream& os, float value, bool& first)
{
    if (!first) {
        os << ',';
    }
    first = false;
    os << std::setprecision(9) << value;
}

void TrafficLocoLogger::append_csv_int(std::ostream& os, long long value, bool& first)
{
    if (!first) {
        os << ',';
    }
    first = false;
    os << value;
}

void TrafficLocoLogger::append_csv_uint(std::ostream& os, unsigned long long value, bool& first)
{
    if (!first) {
        os << ',';
    }
    first = false;
    os << value;
}

TrafficLocoLogger::CsvStream& TrafficLocoLogger::stream(const std::string& name)
{
    return streams_.at(name);
}

void TrafficLocoLogger::open_stream(const std::string& name, const std::string& header_line)
{
    auto path = session_dir_ / (name + ".csv");
    auto& s = streams_[name];
    s.file.open(path, std::ios::out | std::ios::trunc);
    if (!s.file.is_open()) {
        throw std::runtime_error("TrafficLocoLogger: failed to open " + path.string());
    }
    s.file << header_line << '\n';
    s.header_written = true;
}

void TrafficLocoLogger::open(const std::filesystem::path& dir,
                             const std::unordered_map<std::string, std::vector<std::string>>& obs_term_names,
                             const std::string& session_prefix)
{
    close();

    obs_term_order_.clear();
    obs_columns_.clear();
    for (const auto& group : obs_term_names) {
        for (const auto& term : group.second) {
            obs_term_order_.push_back(term);
        }
    }

    session_dir_ = dir / (session_prefix + "_" + timestamp_string());
    std::filesystem::create_directories(session_dir_);
    streams_.clear();

    open_stream("meta", "timestamp,step_id,fsm_state,arm_phase,arm_motion_name");

    open_stream(
        "policy",
        "timestamp,step_id,arm_phase,arm_motion_name,"
        "policy_raw_0,policy_raw_1,policy_raw_2,policy_raw_3,policy_raw_4,policy_raw_5,"
        "policy_raw_6,policy_raw_7,policy_raw_8,policy_raw_9,policy_raw_10,policy_raw_11,"
        "policy_processed_0,policy_processed_1,policy_processed_2,policy_processed_3,"
        "policy_processed_4,policy_processed_5,policy_processed_6,policy_processed_7,"
        "policy_processed_8,policy_processed_9,policy_processed_10,policy_processed_11,"
        "base_roll,base_pitch,base_yaw,"
        "waist_yaw_q,waist_roll_q,waist_pitch_q,"
        "cmd_waist_yaw_q,cmd_waist_roll_q,cmd_waist_pitch_q,"
        "torso_roll_est,torso_pitch_est");

    open_stream("cmd_legs", "timestamp,step_id," + leg_cmd_header());
    open_stream(
        "cmd_body",
        "timestamp,step_id,"
        "cmd_waist_yaw_q,cmd_waist_yaw_dq,cmd_waist_yaw_tau,cmd_waist_yaw_kp,cmd_waist_yaw_kd,"
        "cmd_waist_roll_q,cmd_waist_roll_dq,cmd_waist_roll_tau,cmd_waist_roll_kp,cmd_waist_roll_kd,"
        "cmd_waist_pitch_q,cmd_waist_pitch_dq,cmd_waist_pitch_tau,cmd_waist_pitch_kp,cmd_waist_pitch_kd,"
        + arm_cmd_header());

    open_stream("state_legs", "timestamp,step_id," + leg_state_header());

    open_stream(
        "state_waist",
        "timestamp,step_id,"
        "waist_yaw_q,waist_yaw_dq,waist_yaw_ddq,waist_yaw_tau_est,"
        "waist_roll_q,waist_roll_dq,waist_roll_ddq,waist_roll_tau_est,"
        "waist_pitch_q,waist_pitch_dq,waist_pitch_ddq,waist_pitch_tau_est,"
        "cmd_waist_yaw_q,cmd_waist_roll_q,cmd_waist_pitch_q");

    open_stream("state_arms", "timestamp,step_id," + arm_state_header() + "," + arm_cmd_header());

    open_stream(
        "imu_base",
        "timestamp,step_id,state_tick,"
        "imu_quat_w,imu_quat_x,imu_quat_y,imu_quat_z,"
        "imu_gyro_x,imu_gyro_y,imu_gyro_z,"
        "imu_acc_x,imu_acc_y,imu_acc_z,"
        "base_roll,base_pitch,base_yaw,imu_temperature");

    // obs header is written lazily on first row (depends on obs term sizes)
    {
        auto path = session_dir_ / "obs.csv";
        auto& s = streams_["obs"];
        s.file.open(path, std::ios::out | std::ios::trunc);
        if (!s.file.is_open()) {
            throw std::runtime_error("TrafficLocoLogger: failed to open " + path.string());
        }
        s.header_written = false;
    }

    opened_ = true;
    spdlog::info("TrafficLocoLogger: recording session {}", session_dir_.string());
}

void TrafficLocoLogger::close()
{
    for (auto& [name, s] : streams_) {
        if (s.file.is_open()) {
            s.file.flush();
            s.file.close();
        }
    }
    streams_.clear();
    if (opened_) {
        spdlog::info("TrafficLocoLogger: closed session {}", session_dir_.string());
    }
    opened_ = false;
    obs_columns_.clear();
}

void TrafficLocoLogger::write_obs_header(const TrafficLocoLogSnapshot& snapshot)
{
    auto& s = stream("obs");
    if (s.header_written) {
        return;
    }

    obs_columns_.clear();
    std::ostringstream header;
    bool first = true;
    auto add_col = [&](const std::string& name) {
        obs_columns_.push_back(name);
        append_csv_value(header, name, first);
    };

    add_col("timestamp");
    add_col("step_id");
    add_col("arm_phase");
    add_col("arm_motion_name");
    for (const auto& term : obs_term_order_) {
        const auto it = snapshot.obs_terms.find(term);
        const size_t n = (it != snapshot.obs_terms.end()) ? it->second.size() : 0;
        for (size_t i = 0; i < n; ++i) {
            add_col("obs_" + term + "_" + std::to_string(i));
        }
    }

    s.file << header.str() << '\n';
    s.header_written = true;
}

void TrafficLocoLogger::write_meta_row(float timestamp, const TrafficLocoLogSnapshot& snapshot)
{
    std::ostringstream row;
    bool first = true;
    append_csv_float(row, timestamp, first);
    append_csv_int(row, snapshot.step_id, first);
    append_csv_value(row, snapshot.fsm_state, first);
    append_csv_value(row, snapshot.arm_phase, first);
    append_csv_value(row, snapshot.arm_motion_name, first);
    stream("meta").file << row.str() << '\n';
}

void TrafficLocoLogger::write_policy_row(float timestamp,
                                         const TrafficLocoLogSnapshot& snapshot,
                                         const LowCmd_t& lowcmd,
                                         const LowState_t& lowstate)
{
    const auto& cmd_msg = lowcmd.msg_;
    const auto& state_msg = lowstate.msg_;
    const auto& imu = state_msg.imu_state();

    const float base_roll = imu.rpy()[0];
    const float base_pitch = imu.rpy()[1];
    const float base_yaw = imu.rpy()[2];

    const float waist_yaw_q = state_msg.motor_state()[kWaistYaw].q();
    const float waist_roll_q = state_msg.motor_state()[kWaistRoll].q();
    const float waist_pitch_q = state_msg.motor_state()[kWaistPitch].q();

    const float cmd_waist_yaw_q = cmd_msg.motor_cmd()[kWaistYaw].q();
    const float cmd_waist_roll_q = cmd_msg.motor_cmd()[kWaistRoll].q();
    const float cmd_waist_pitch_q = cmd_msg.motor_cmd()[kWaistPitch].q();

    // Small-angle approximation: pelvis IMU + waist joints.
    const float torso_roll_est = base_roll + waist_roll_q;
    const float torso_pitch_est = base_pitch + waist_pitch_q;

    std::ostringstream row;
    bool first = true;
    append_csv_float(row, timestamp, first);
    append_csv_int(row, snapshot.step_id, first);
    append_csv_value(row, snapshot.arm_phase, first);
    append_csv_value(row, snapshot.arm_motion_name, first);

    for (int i = 0; i < 12; ++i) {
        append_csv_float(row, i < (int)snapshot.policy_raw.size() ? snapshot.policy_raw[i] : 0.f, first);
    }
    for (int i = 0; i < 12; ++i) {
        append_csv_float(row, i < (int)snapshot.policy_processed.size() ? snapshot.policy_processed[i] : 0.f, first);
    }

    append_csv_float(row, base_roll, first);
    append_csv_float(row, base_pitch, first);
    append_csv_float(row, base_yaw, first);
    append_csv_float(row, waist_yaw_q, first);
    append_csv_float(row, waist_roll_q, first);
    append_csv_float(row, waist_pitch_q, first);
    append_csv_float(row, cmd_waist_yaw_q, first);
    append_csv_float(row, cmd_waist_roll_q, first);
    append_csv_float(row, cmd_waist_pitch_q, first);
    append_csv_float(row, torso_roll_est, first);
    append_csv_float(row, torso_pitch_est, first);

    stream("policy").file << row.str() << '\n';
}

void TrafficLocoLogger::write_cmd_legs_row(float timestamp, long step_id, const LowCmd_t& lowcmd)
{
    std::ostringstream row;
    bool first = true;
    append_csv_float(row, timestamp, first);
    append_csv_int(row, step_id, first);
    append_leg_cmd(row, lowcmd, first);
    stream("cmd_legs").file << row.str() << '\n';
}

void TrafficLocoLogger::write_cmd_body_row(float timestamp, long step_id, const LowCmd_t& lowcmd)
{
    const auto& cmd_msg = lowcmd.msg_;
    std::ostringstream row;
    bool first = true;
    append_csv_float(row, timestamp, first);
    append_csv_int(row, step_id, first);

    for (int j : {kWaistYaw, kWaistRoll, kWaistPitch}) {
        const auto& m = cmd_msg.motor_cmd()[j];
        append_csv_float(row, m.q(), first);
        append_csv_float(row, m.dq(), first);
        append_csv_float(row, m.tau(), first);
        append_csv_float(row, m.kp(), first);
        append_csv_float(row, m.kd(), first);
    }
    append_arm_cmd(row, lowcmd, first);
    stream("cmd_body").file << row.str() << '\n';
}

void TrafficLocoLogger::write_state_legs_row(float timestamp, long step_id, const LowState_t& lowstate)
{
    std::ostringstream row;
    bool first = true;
    append_csv_float(row, timestamp, first);
    append_csv_int(row, step_id, first);
    append_leg_state(row, lowstate, first);
    stream("state_legs").file << row.str() << '\n';
}

void TrafficLocoLogger::write_state_waist_row(float timestamp,
                                                long step_id,
                                                const LowCmd_t& lowcmd,
                                                const LowState_t& lowstate)
{
    const auto& cmd_msg = lowcmd.msg_;
    const auto& state_msg = lowstate.msg_;
    std::ostringstream row;
    bool first = true;
    append_csv_float(row, timestamp, first);
    append_csv_int(row, step_id, first);

    for (int j : {kWaistYaw, kWaistRoll, kWaistPitch}) {
        const auto& m = state_msg.motor_state()[j];
        append_csv_float(row, m.q(), first);
        append_csv_float(row, m.dq(), first);
        append_csv_float(row, m.ddq(), first);
        append_csv_float(row, m.tau_est(), first);
    }

    append_csv_float(row, cmd_msg.motor_cmd()[kWaistYaw].q(), first);
    append_csv_float(row, cmd_msg.motor_cmd()[kWaistRoll].q(), first);
    append_csv_float(row, cmd_msg.motor_cmd()[kWaistPitch].q(), first);

    stream("state_waist").file << row.str() << '\n';
}

void TrafficLocoLogger::write_state_arms_row(float timestamp,
                                               long step_id,
                                               const LowCmd_t& lowcmd,
                                               const LowState_t& lowstate)
{
    std::ostringstream row;
    bool first = true;
    append_csv_float(row, timestamp, first);
    append_csv_int(row, step_id, first);
    append_arm_state(row, lowstate, first);
    append_arm_cmd(row, lowcmd, first);
    stream("state_arms").file << row.str() << '\n';
}

void TrafficLocoLogger::write_imu_row(float timestamp, long step_id, const LowState_t& lowstate)
{
    const auto& state_msg = lowstate.msg_;
    const auto& imu = state_msg.imu_state();

    std::ostringstream row;
    bool first = true;
    append_csv_float(row, timestamp, first);
    append_csv_int(row, step_id, first);
    append_csv_uint(row, state_msg.tick(), first);

    append_csv_float(row, imu.quaternion()[0], first);
    append_csv_float(row, imu.quaternion()[1], first);
    append_csv_float(row, imu.quaternion()[2], first);
    append_csv_float(row, imu.quaternion()[3], first);
    append_csv_float(row, imu.gyroscope()[0], first);
    append_csv_float(row, imu.gyroscope()[1], first);
    append_csv_float(row, imu.gyroscope()[2], first);
    append_csv_float(row, imu.accelerometer()[0], first);
    append_csv_float(row, imu.accelerometer()[1], first);
    append_csv_float(row, imu.accelerometer()[2], first);
    append_csv_float(row, imu.rpy()[0], first);
    append_csv_float(row, imu.rpy()[1], first);
    append_csv_float(row, imu.rpy()[2], first);
    append_csv_int(row, imu.temperature(), first);

    stream("imu_base").file << row.str() << '\n';
}

void TrafficLocoLogger::write_obs_row(float timestamp, const TrafficLocoLogSnapshot& snapshot)
{
    write_obs_header(snapshot);

    std::ostringstream row;
    bool first = true;
    append_csv_float(row, timestamp, first);
    append_csv_int(row, snapshot.step_id, first);
    append_csv_value(row, snapshot.arm_phase, first);
    append_csv_value(row, snapshot.arm_motion_name, first);

    for (const auto& term : obs_term_order_) {
        const auto it = snapshot.obs_terms.find(term);
        if (it == snapshot.obs_terms.end()) {
            continue;
        }
        for (float v : it->second) {
            append_csv_float(row, v, first);
        }
    }

    stream("obs").file << row.str() << '\n';
}

void TrafficLocoLogger::write_row(const TrafficLocoLogSnapshot& snapshot,
                                    const LowCmd_t& lowcmd,
                                    const LowState_t& lowstate)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (!opened_) {
        return;
    }

    const float timestamp = (float)timestamp_seconds();
    write_meta_row(timestamp, snapshot);
    write_policy_row(timestamp, snapshot, lowcmd, lowstate);
    write_cmd_legs_row(timestamp, snapshot.step_id, lowcmd);
    write_cmd_body_row(timestamp, snapshot.step_id, lowcmd);
    write_state_legs_row(timestamp, snapshot.step_id, lowstate);
    write_state_waist_row(timestamp, snapshot.step_id, lowcmd, lowstate);
    write_state_arms_row(timestamp, snapshot.step_id, lowcmd, lowstate);
    write_imu_row(timestamp, snapshot.step_id, lowstate);
    write_obs_row(timestamp, snapshot);
}
