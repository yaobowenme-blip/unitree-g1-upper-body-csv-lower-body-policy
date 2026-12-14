#include "DeployTrackLogger.h"

#include <cmath>
#include <iomanip>
#include <limits>
#include <spdlog/spdlog.h>
#include <sstream>

namespace {
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
}

std::string DeployTrackLogger::header(bool include_target_csv_hold)
{
    std::ostringstream oss;
    oss << "timestamp,step_id,fsm_state,phase,motion_id,motion_name,motion_frame,motion_t,vel_cmd_source,"
        << "cmd_vx,cmd_vy,cmd_yaw,act_vx,act_vy,act_yaw";
    for (int j = 0; j < deploy_helpers::kNumJoints; ++j) {
        oss << ",target_q_" << j;
    }
    for (int j = 0; j < deploy_helpers::kNumJoints; ++j) {
        oss << ",actual_q_" << j;
    }
    if (include_target_csv_hold) {
        for (int i = 0; i < deploy_helpers::kArmDof; ++i) {
            oss << ",target_csv_q_" << i;
        }
    }
    return oss.str();
}

void DeployTrackLogger::append_float(std::ostream& os, float v, bool& first)
{
    if (!first) {
        os << ',';
    }
    first = false;
    if (std::isnan(v)) {
        return;
    }
    os << std::setprecision(9) << v;
}

void DeployTrackLogger::append_int(std::ostream& os, long v, bool& first)
{
    if (!first) {
        os << ',';
    }
    first = false;
    os << v;
}

void DeployTrackLogger::append_str(std::ostream& os, const std::string& v, bool& first)
{
    if (!first) {
        os << ',';
    }
    first = false;
    os << v;
}

void DeployTrackLogger::open(
    const std::filesystem::path& session_dir,
    const deploy_helpers::LoggingConfig& cfg,
    bool include_target_csv_hold)
{
    if (!cfg.enabled || !cfg.write_track) {
        return;
    }
    include_target_csv_hold_ = include_target_csv_hold && cfg.write_target_csv_hold;
    track_.open(session_dir / "track.csv");
    if (!track_.is_open()) {
        throw std::runtime_error("DeployTrackLogger: failed to open track.csv");
    }
    track_ << header(include_target_csv_hold_) << '\n';
    opened_ = true;
    rows_ = 0;
    spdlog::info("DeployTrackLogger: {}", (session_dir / "track.csv").string());
}

void DeployTrackLogger::close()
{
    if (track_.is_open()) {
        track_.close();
    }
    opened_ = false;
}

void DeployTrackLogger::write_row(
    long step_id,
    const std::string& fsm_state,
    const std::string& phase,
    int motion_id,
    const std::string& motion_name,
    int motion_frame,
    float motion_t,
    const std::string& vel_cmd_source,
    float cmd_vx,
    float cmd_vy,
    float cmd_yaw,
    float act_vx,
    float act_vy,
    float act_yaw,
    const std::vector<float>& target_q,
    const std::vector<float>& actual_q,
    const std::vector<float>& target_csv_q)
{
    if (!opened_) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const double ts = std::chrono::duration<double>(
        std::chrono::system_clock::now().time_since_epoch()).count();

    std::ostringstream row;
    row << std::setprecision(17) << ts << ',' << step_id << ',' << fsm_state << ',' << phase << ',';
    bool first = true;
    append_int(row, motion_id, first);
    append_str(row, motion_name, first);
    append_int(row, motion_frame, first);
    append_float(row, motion_t, first);
    append_str(row, vel_cmd_source, first);
    append_float(row, cmd_vx, first);
    append_float(row, cmd_vy, first);
    append_float(row, cmd_yaw, first);
    append_float(row, act_vx, first);
    append_float(row, act_vy, first);
    append_float(row, act_yaw, first);

    for (int j = 0; j < deploy_helpers::kNumJoints; ++j) {
        float v = (j < (int)target_q.size()) ? target_q[j] : kNaN;
        append_float(row, v, first);
    }
    for (int j = 0; j < deploy_helpers::kNumJoints; ++j) {
        float v = (j < (int)actual_q.size()) ? actual_q[j] : kNaN;
        append_float(row, v, first);
    }
    if (include_target_csv_hold_) {
        for (int i = 0; i < deploy_helpers::kArmDof; ++i) {
            float v = (i < (int)target_csv_q.size()) ? target_csv_q[i] : kNaN;
            append_float(row, v, first);
        }
    }
    track_ << row.str() << '\n';
    ++rows_;
}
