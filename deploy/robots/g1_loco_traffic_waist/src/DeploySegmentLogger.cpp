#include "DeploySegmentLogger.h"

#include "log_collectors.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <memory>
#include <spdlog/spdlog.h>
#include <sstream>

constexpr std::size_t kLegLogBufSize = 1 << 16;
constexpr int kLegFlushEveryRows = 250;

namespace {
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

std::string waist_header()
{
    return "timestamp,time_s,step_id,phase,segment_id,"
           "waist_yaw_q,waist_yaw_q_des,waist_yaw_qd,waist_yaw_tau_est,waist_yaw_tau_cmd,"
           "waist_roll_q,waist_roll_q_des,waist_roll_qd,waist_roll_tau_est,waist_roll_tau_cmd,"
           "waist_pitch_q,waist_pitch_q_des,waist_pitch_qd,waist_pitch_tau_est,waist_pitch_tau_cmd,"
           "test_phase,tau_test,"
           "theta_ref,theta_err,tau_raw,tau_fb,fb_enable,"
           "motion_name,motion_t,waist_pitch_tau_ff";
}

std::string pelvis_header()
{
    return "timestamp,time_s,step_id,phase,segment_id,"
           "pelvis_quat_w,pelvis_quat_x,pelvis_quat_y,pelvis_quat_z,"
           "pelvis_roll,pelvis_pitch,pelvis_yaw,"
           "pelvis_gyro_x,pelvis_gyro_y,pelvis_gyro_z";
}

std::string torso_header()
{
    return "timestamp,time_s,step_id,phase,segment_id,"
           "torso_quat_w,torso_quat_x,torso_quat_y,torso_quat_z,"
           "torso_roll,torso_pitch,torso_yaw,"
           "torso_gyro_x,torso_gyro_y,torso_gyro_z,torso_src";
}

std::string slim_track_header(bool include_target_csv_hold)
{
    std::ostringstream oss;
    oss << "timestamp,time_s,step_id,fsm_state,phase,segment_id,motion_id,motion_name,motion_frame,motion_t,vel_cmd_source,"
        << "cmd_vx,cmd_vy,cmd_yaw,act_vx,act_vy,act_yaw";
    for (int j = 0; j < deploy_helpers::kLegJoints; ++j) {
        oss << ",target_q_" << j;
    }
    for (int j = 0; j < deploy_helpers::kLegJoints; ++j) {
        oss << ",actual_q_" << j;
    }
    for (int j = deploy_helpers::kArmBegin; j < deploy_helpers::kArmBegin + deploy_helpers::kArmDof; ++j) {
        oss << ",target_q_" << j;
    }
    for (int j = deploy_helpers::kArmBegin; j < deploy_helpers::kArmBegin + deploy_helpers::kArmDof; ++j) {
        oss << ",actual_q_" << j;
    }
    if (include_target_csv_hold) {
        for (int i = 0; i < deploy_helpers::kArmDof; ++i) {
            oss << ",target_csv_q_" << i;
        }
    }
    return oss.str();
}

void append_waist_joint(std::ostream& row, const log_collectors::WaistJointSample& j, bool& first)
{
    DeploySegmentLogger::append_float(row, j.q, first);
    DeploySegmentLogger::append_float(row, j.q_des, first);
    DeploySegmentLogger::append_float(row, j.qd, first);
    DeploySegmentLogger::append_float(row, j.tau_est, first);
    DeploySegmentLogger::append_float(row, j.tau_cmd, first);
}

std::string leg_state_header(const std::vector<deploy_helpers::LegJointDiag>& mapping)
{
    std::ostringstream oss;
    oss << "timestamp,time_s,step_id,motion_t,phase,segment_id";
    for (const auto& j : mapping) {
        oss << ',' << j.slot << "_q"
            << ',' << j.slot << "_qd"
            << ',' << j.slot << "_tau_est";
    }
    return oss.str();
}

std::string leg_cmd_header(const std::vector<deploy_helpers::LegJointDiag>& mapping)
{
    std::ostringstream oss;
    oss << "timestamp,time_s,step_id,motion_t,phase,segment_id";
    for (const auto& j : mapping) {
        oss << ',' << j.slot << "_q_des";
    }
    return oss.str();
}

std::string leg_policy_header()
{
    std::ostringstream oss;
    oss << "timestamp,policy_step_id,motion_t,phase,segment_id";
    for (int i = 0; i < deploy_helpers::kLegJoints; ++i) {
        oss << ",action_" << i;
    }
    return oss.str();
}

std::string action_motor_header(int n_action)
{
    std::ostringstream oss;
    oss << "timestamp,step_id,policy_step_id,motion_t,phase,segment_id";
    for (int i = 0; i < n_action; ++i) {
        oss << ",action_raw_" << i
            << ",q_des_" << i
            << ",motor_id_" << i
            << ",motor_q_cmd_" << i;
    }
    return oss.str();
}

void prepare_buffered_ofstream(std::ofstream& file,
                               std::unique_ptr<char[]>& buf,
                               const std::filesystem::path& path)
{
    buf = std::make_unique<char[]>(kLegLogBufSize);
    file.rdbuf()->pubsetbuf(buf.get(), static_cast<std::streamsize>(kLegLogBufSize));
    file.open(path);
}

}  // namespace

void DeploySegmentLogger::set_leg_mapping(std::vector<deploy_helpers::LegJointDiag> mapping)
{
    leg_mapping_ = std::move(mapping);
    if (printed_leg_mapping_ || leg_mapping_.empty()) {
        return;
    }
    printed_leg_mapping_ = true;
    spdlog::info("leg mapping (slot, joint_name, motor_index, policy_action_index):");
    for (const auto& j : leg_mapping_) {
        spdlog::info("  {}  {}  motor={}  action={}",
                     j.slot, j.joint_name, j.motor_index, j.policy_action_index);
    }
}

void DeploySegmentLogger::set_action_motor_ids(std::vector<int> motor_ids)
{
    action_motor_ids_ = std::move(motor_ids);
    spdlog::info("action_motor mapping (action_index -> motor_id), n={}",
                 action_motor_ids_.size());
    for (int i = 0; i < (int)action_motor_ids_.size(); ++i) {
        spdlog::info("  action_{} -> motor_{}", i, action_motor_ids_[i]);
    }
}

void DeploySegmentLogger::append_float(std::ostream& os, float v, bool& first)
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

void DeploySegmentLogger::append_double(std::ostream& os, double v, bool& first)
{
    if (!first) {
        os << ',';
    }
    first = false;
    if (std::isnan(v)) {
        return;
    }
    os << std::setprecision(17) << v;
}

void DeploySegmentLogger::append_int(std::ostream& os, long v, bool& first)
{
    if (!first) {
        os << ',';
    }
    first = false;
    os << v;
}

void DeploySegmentLogger::append_str(std::ostream& os, const std::string& v, bool& first)
{
    if (!first) {
        os << ',';
    }
    first = false;
    os << v;
}

double DeploySegmentLogger::now_seconds()
{
    return std::chrono::duration<double>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

void DeploySegmentLogger::open(const std::filesystem::path& session_dir,
                               const deploy_helpers::LoggingConfig& cfg)
{
    close();
    if (!cfg.enabled || !cfg.write_segmented_track) {
        return;
    }
    cfg_ = cfg;
    session_dir_ = session_dir;
    include_target_csv_hold_ = cfg.write_target_csv_hold;
    segments_index_.open(session_dir / "segments_index.csv");
    if (!segments_index_.is_open()) {
        throw std::runtime_error("DeploySegmentLogger: failed to open segments_index.csv");
    }
    segments_index_
        << "segment_id,kind,motion_name,start_ts,end_ts,rows,rel_dir\n";
    opened_ = true;
    spdlog::info("DeploySegmentLogger: session {}", session_dir.string());
}

void DeploySegmentLogger::close()
{
    close_segment();
    if (segments_index_.is_open()) {
        segments_index_.close();
    }
    opened_ = false;
}

std::string DeploySegmentLogger::next_segment_id(const std::string& kind,
                                                 const std::string& motion_name)
{
    if (kind == "gesture") {
        const std::string token = deploy_helpers::sanitize_segment_token(motion_name);
        const int idx = ++gesture_counts_[token];
        std::ostringstream oss;
        oss << token << '_' << std::setw(4) << std::setfill('0') << idx;
        return oss.str();
    }
    if (kind == "walk") {
        std::ostringstream oss;
        oss << "walk_" << std::setw(4) << std::setfill('0') << ++walk_count_;
        return oss.str();
    }
    std::ostringstream oss;
    oss << "stand_" << std::setw(4) << std::setfill('0') << ++stand_count_;
    return oss.str();
}

void DeploySegmentLogger::open_segment(const std::string& kind, const std::string& motion_name)
{
    close_segment();

    OpenSegment seg;
    seg.kind = kind;
    seg.motion_name = motion_name;
    seg.segment_id = next_segment_id(kind, motion_name);
    seg.start_ts = now_seconds();
    seg.start_step_id = -1;
    seg.dir = session_dir_ / kind / seg.segment_id;
    std::filesystem::create_directories(seg.dir);

    if (cfg_.write_waist_log) {
        seg.waist.open(seg.dir / "waist.csv");
        if (!seg.waist.is_open()) {
            throw std::runtime_error("DeploySegmentLogger: failed to open waist.csv");
        }
        seg.waist << waist_header() << '\n';
    }
    if (cfg_.write_action_motor_log) {
        seg.action_motor.open(seg.dir / "action_motor.csv");
        if (!seg.action_motor.is_open()) {
            throw std::runtime_error("DeploySegmentLogger: failed to open action_motor.csv");
        }
        const int n = action_motor_ids_.empty()
            ? 15
            : static_cast<int>(action_motor_ids_.size());
        seg.action_motor << action_motor_header(n) << '\n';
    }
    if (cfg_.write_pelvis_log) {
        seg.pelvis.open(seg.dir / "pelvis.csv");
        if (!seg.pelvis.is_open()) {
            throw std::runtime_error("DeploySegmentLogger: failed to open pelvis.csv");
        }
        seg.pelvis << pelvis_header() << '\n';
    }
    if (cfg_.write_slim_track) {
        seg.track.open(seg.dir / "track.csv");
        if (!seg.track.is_open()) {
            throw std::runtime_error("DeploySegmentLogger: failed to open track.csv");
        }
        seg.track << slim_track_header(include_target_csv_hold_) << '\n';
    }

    if (kind == "gesture" || kind == "walk") {
        leg_post_active_ = false;
    }

    if (should_open_leg_logs(kind)) {
        open_leg_logs(seg);
    }

    segment_ = std::move(seg);
    active_kind_ = kind;
    has_pending_ = false;
    spdlog::info("DeploySegmentLogger: opened segment {}/{}", kind, segment_->segment_id);
}

void DeploySegmentLogger::close_segment()
{
    if (!segment_.has_value()) {
        return;
    }
    const double end_ts = now_seconds();
    write_segment_index_row(*segment_, end_ts);

    if (segment_->kind == "gesture") {
        leg_post_active_ = true;
        leg_post_until_ = std::chrono::steady_clock::now()
            + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                  std::chrono::duration<double>(cfg_.leg_post_max_s));
    }

    close_leg_logs(*segment_);
    if (segment_->waist.is_open()) segment_->waist.close();
    if (segment_->action_motor.is_open()) segment_->action_motor.close();
    if (segment_->pelvis.is_open()) segment_->pelvis.close();
    if (segment_->torso.is_open()) segment_->torso.close();
    if (segment_->track.is_open()) segment_->track.close();

    spdlog::info("DeploySegmentLogger: closed segment {} rows={}",
                 segment_->segment_id,
                 segment_->rows);
    segment_.reset();
    active_kind_.clear();
}

void DeploySegmentLogger::write_segment_index_row(const OpenSegment& seg, double end_ts)
{
    if (!segments_index_.is_open()) {
        return;
    }
    const std::string rel = (seg.kind + "/" + seg.segment_id);
    segments_index_ << seg.segment_id << ','
                    << seg.kind << ','
                    << seg.motion_name << ','
                    << seg.start_ts << ','
                    << end_ts << ','
                    << seg.rows << ','
                    << rel << '\n';

    if (seg.logger_dt_n > 0) {
        const double dt_mean = seg.logger_dt_sum_ms / static_cast<double>(seg.logger_dt_n);
        std::ofstream stats(seg.dir / "logger_stats.csv");
        if (stats.is_open()) {
            stats << "key,value\n";
            stats << "logger_dt_mean_ms," << dt_mean << "\n";
            stats << "logger_dt_max_ms," << seg.logger_dt_max_ms << "\n";
            stats << "logger_dt_samples," << seg.logger_dt_n << "\n";
            stats << "mujoco_realtime_factor,n/a\n";
        }
        spdlog::info("DeploySegmentLogger: {} logger_dt mean={:.3f} ms max={:.3f} ms n={}",
                     seg.segment_id, dt_mean, seg.logger_dt_max_ms, seg.logger_dt_n);
    }
}

void DeploySegmentLogger::on_control_step(bool arm_playing,
                                          bool arm_play_started,
                                          bool arm_play_ended,
                                          const std::string& phase,
                                          const std::string& motion_name)
{
    if (!opened_) {
        return;
    }

    const std::string target_kind = deploy_helpers::segment_kind_from_phase(phase);
    const auto now = std::chrono::steady_clock::now();

    if (arm_play_started) {
        open_segment("gesture", motion_name);
        return;
    }
    if (arm_play_ended) {
        if (segment_.has_value()) {
            close_segment();
        }
        // Open the next segment immediately so logging stays continuous across
        // gesture end. The debounce is only for stand/walk phase flicker.
        open_segment(target_kind, "");
        has_pending_ = false;
        return;
    }
    if (arm_playing) {
        if (!segment_.has_value() || active_kind_ != "gesture") {
            open_segment("gesture", motion_name);
        }
        return;
    }

    if (segment_.has_value() && active_kind_ == target_kind) {
        has_pending_ = false;
        return;
    }

    if (!has_pending_ || pending_kind_ != target_kind) {
        pending_kind_ = target_kind;
        pending_since_ = now;
        has_pending_ = true;
    }

    const double elapsed = std::chrono::duration<double>(now - pending_since_).count();
    if (elapsed < cfg_.segment_debounce_s) {
        return;
    }

    if (segment_.has_value()) {
        close_segment();
    }
    open_segment(pending_kind_, "");
    has_pending_ = false;
}

void DeploySegmentLogger::append_row_time_fields(std::ostream& out,
                                                 bool& first,
                                                 const DeployLogRow& row,
                                                 double ts)
{
    if (segment_->start_step_id < 0) {
        segment_->start_step_id = row.step_id;
    }
    // Wall-clock relative time (matches plot_segment_body_log: timestamp - timestamp[0]).
    // Do NOT use policy step_dt * control step_id (that is ~20x too fast at 1 kHz logging).
    if (!segment_->has_time0) {
        segment_->has_time0 = true;
        segment_->time0_ts = ts;
    }
    const double time_s = ts - segment_->time0_ts;
    append_double(out, ts, first);
    append_double(out, time_s, first);
    append_int(out, row.step_id, first);
}

void DeploySegmentLogger::write_waist_row(const DeployLogRow& row,
                                          const LowCmd_t& lowcmd,
                                          const LowState_t& lowstate)
{
    if (!segment_.has_value() || !segment_->waist.is_open()) {
        return;
    }
    const auto waist = log_collectors::read_waist_from_lowstate(lowcmd, lowstate);
    const double ts = now_seconds();
    std::ostringstream out;
    bool first = true;
    append_row_time_fields(out, first, row, ts);
    append_str(out, row.phase, first);
    append_str(out, segment_->segment_id, first);
    append_waist_joint(out, waist.yaw, first);
    append_waist_joint(out, waist.roll, first);
    append_waist_joint(out, waist.pitch, first);


    
    append_str(out, row.test_phase, first);
    append_float(out, row.tau_test, first);

    append_float(out, row.theta_ref, first);
    append_float(out, row.theta_err, first);
    append_float(out, row.tau_raw, first);
    append_float(out, row.tau_fb, first);
    append_float(out, row.fb_enable, first);
    append_str(out, row.motion_name, first);
    append_float(out, row.motion_t, first);
    append_float(out, row.waist_pitch_tau_ff, first);

    segment_->waist << out.str() << '\n';
}

void DeploySegmentLogger::write_pelvis_row(const DeployLogRow& row, const LowState_t& lowstate)
{
    if (!segment_.has_value() || !segment_->pelvis.is_open()) {
        return;
    }
    const auto pelvis = log_collectors::read_pelvis_from_lowstate(lowstate);
    const double ts = now_seconds();
    std::ostringstream out;
    bool first = true;
    append_row_time_fields(out, first, row, ts);
    append_str(out, row.phase, first);
    append_str(out, segment_->segment_id, first);
    append_float(out, pelvis.quat_w, first);
    append_float(out, pelvis.quat_x, first);
    append_float(out, pelvis.quat_y, first);
    append_float(out, pelvis.quat_z, first);
    append_float(out, pelvis.roll, first);
    append_float(out, pelvis.pitch, first);
    append_float(out, pelvis.yaw, first);
    append_float(out, pelvis.gyro_x, first);
    append_float(out, pelvis.gyro_y, first);
    append_float(out, pelvis.gyro_z, first);
    segment_->pelvis << out.str() << '\n';
}

void DeploySegmentLogger::write_torso_row(const DeployLogRow& row,
                                          TorsoStateSubscriber* torso_sub)
{
    if (!segment_.has_value() || !cfg_.write_torso_log) {
        return;
    }
    if (cfg_.torso_log_mode == "sim_only") {
        const auto torso = log_collectors::read_torso_from_subscriber(torso_sub);
        if (!torso.valid) {
            return;
        }
        if (!segment_->has_torso) {
            segment_->torso.open(segment_->dir / "torso.csv");
            if (!segment_->torso.is_open()) {
                spdlog::warn("DeploySegmentLogger: failed to open torso.csv for segment {}",
                             segment_->segment_id);
                return;
            }
            segment_->torso << torso_header() << '\n';
            segment_->has_torso = true;
        }
        const double ts = now_seconds();
        std::ostringstream out;
        bool first = true;
        append_row_time_fields(out, first, row, ts);
        append_str(out, row.phase, first);
        append_str(out, segment_->segment_id, first);
        append_float(out, torso.quat_w, first);
        append_float(out, torso.quat_x, first);
        append_float(out, torso.quat_y, first);
        append_float(out, torso.quat_z, first);
        append_float(out, torso.roll, first);
        append_float(out, torso.pitch, first);
        append_float(out, torso.yaw, first);
        append_float(out, torso.gyro_x, first);
        append_float(out, torso.gyro_y, first);
        append_float(out, torso.gyro_z, first);
        append_str(out, torso.src, first);
        segment_->torso << out.str() << '\n';
    }
}

void DeploySegmentLogger::write_track_row(const DeployLogRow& row)
{
    if (!segment_.has_value() || !segment_->track.is_open()) {
        return;
    }
    const double ts = now_seconds();
    std::ostringstream out;
    bool first = true;
    append_row_time_fields(out, first, row, ts);
    append_str(out, row.fsm_state, first);
    append_str(out, row.phase, first);
    append_str(out, segment_->segment_id, first);
    append_int(out, row.motion_id, first);
    append_str(out, row.motion_name, first);
    append_int(out, row.motion_frame, first);
    append_float(out, row.motion_t, first);
    append_str(out, row.vel_cmd_source, first);
    append_float(out, row.cmd_vx, first);
    append_float(out, row.cmd_vy, first);
    append_float(out, row.cmd_yaw, first);
    append_float(out, row.act_vx, first);
    append_float(out, row.act_vy, first);
    append_float(out, row.act_yaw, first);

    auto write_joint = [&](int j, const std::vector<float>& vals) {
        float v = (j < (int)vals.size()) ? vals[j] : kNaN;
        append_float(out, v, first);
    };
    for (int j = 0; j < deploy_helpers::kLegJoints; ++j) {
        write_joint(j, row.target_q);
    }
    for (int j = 0; j < deploy_helpers::kLegJoints; ++j) {
        write_joint(j, row.actual_q);
    }
    for (int j = deploy_helpers::kArmBegin; j < deploy_helpers::kArmBegin + deploy_helpers::kArmDof; ++j) {
        write_joint(j, row.target_q);
    }
    for (int j = deploy_helpers::kArmBegin; j < deploy_helpers::kArmBegin + deploy_helpers::kArmDof; ++j) {
        write_joint(j, row.actual_q);
    }
    if (include_target_csv_hold_) {
        for (int i = 0; i < deploy_helpers::kArmDof; ++i) {
            float v = (i < (int)row.target_csv_q.size()) ? row.target_csv_q[i] : kNaN;
            append_float(out, v, first);
        }
    }
    segment_->track << out.str() << '\n';
}

bool DeploySegmentLogger::should_open_leg_logs(const std::string& kind) const
{
    if (!cfg_.write_leg_log || leg_mapping_.empty()) {
        return false;
    }
    if (kind == "gesture") {
        return true;
    }
    if (kind == "walk") {
        return false;
    }
    if (!leg_post_active_) {
        return false;
    }
    return std::chrono::steady_clock::now() < leg_post_until_;
}

void DeploySegmentLogger::open_leg_logs(OpenSegment& seg)
{
    prepare_buffered_ofstream(seg.leg_state, seg.leg_state_buf, seg.dir / "leg_state.csv");
    prepare_buffered_ofstream(seg.leg_cmd, seg.leg_cmd_buf, seg.dir / "leg_cmd.csv");
    prepare_buffered_ofstream(seg.leg_policy, seg.leg_policy_buf, seg.dir / "leg_policy.csv");
    if (!seg.leg_state.is_open() || !seg.leg_cmd.is_open() || !seg.leg_policy.is_open()) {
        spdlog::warn("DeploySegmentLogger: failed to open leg csv for {}", seg.segment_id);
        close_leg_logs(seg);
        return;
    }
    seg.leg_state << leg_state_header(leg_mapping_) << '\n';
    seg.leg_cmd << leg_cmd_header(leg_mapping_) << '\n';
    seg.leg_policy << leg_policy_header() << '\n';
    write_leg_config(seg.dir);
    seg.legs_open = true;
}

void DeploySegmentLogger::close_leg_logs(OpenSegment& seg)
{
    if (seg.leg_state.is_open()) {
        seg.leg_state.flush();
        seg.leg_state.close();
    }
    if (seg.leg_cmd.is_open()) {
        seg.leg_cmd.flush();
        seg.leg_cmd.close();
    }
    if (seg.leg_policy.is_open()) {
        seg.leg_policy.flush();
        seg.leg_policy.close();
    }
    seg.legs_open = false;
}

void DeploySegmentLogger::maybe_stop_leg_post(double /*now_s*/)
{
    if (!segment_.has_value() || !segment_->legs_open) {
        return;
    }
    if (segment_->kind == "gesture") {
        return;
    }
    if (!leg_post_active_ || std::chrono::steady_clock::now() >= leg_post_until_) {
        close_leg_logs(*segment_);
        leg_post_active_ = false;
    }
}

void DeploySegmentLogger::note_logger_dt(OpenSegment& seg)
{
    const auto now = std::chrono::steady_clock::now();
    if (seg.has_last_write_tp) {
        const double dt_ms =
            std::chrono::duration<double, std::milli>(now - seg.last_write_tp).count();
        seg.logger_dt_sum_ms += dt_ms;
        if (dt_ms > seg.logger_dt_max_ms) {
            seg.logger_dt_max_ms = dt_ms;
        }
        ++seg.logger_dt_n;
    }
    seg.last_write_tp = now;
    seg.has_last_write_tp = true;
}

void DeploySegmentLogger::write_leg_config(const std::filesystem::path& dir)
{
    std::ofstream out(dir / "leg_config.csv");
    if (!out.is_open()) {
        spdlog::warn("DeploySegmentLogger: failed to open leg_config.csv");
        return;
    }
    out << "joint_name,slot,motor_index,policy_action_index,kp,kd,effort_limit,default_q,action_scale,tau_cmd_mode\n";
    for (const auto& j : leg_mapping_) {
        out << j.joint_name << ','
            << j.slot << ','
            << j.motor_index << ','
            << j.policy_action_index << ','
            << j.kp << ','
            << j.kd << ','
            << j.effort_limit << ','
            << j.default_q << ','
            << j.action_scale << ','
            << "PD-only\n";
    }
}

void DeploySegmentLogger::write_leg_state_row(const DeployLogRow& row,
                                              const LowState_t& lowstate,
                                              double ts)
{
    if (!segment_.has_value() || !segment_->leg_state.is_open()) {
        return;
    }
    bool first = true;
    auto& out = segment_->leg_state;
    append_row_time_fields(out, first, row, ts);
    append_float(out, row.motion_t, first);
    append_str(out, row.phase, first);
    append_str(out, segment_->segment_id, first);
    const auto& state_msg = lowstate.msg_;
    for (const auto& j : leg_mapping_) {
        const auto& m = state_msg.motor_state()[j.motor_index];
        append_float(out, m.q(), first);
        append_float(out, m.dq(), first);
        append_float(out, m.tau_est(), first);
    }
    out << '\n';
}

void DeploySegmentLogger::write_leg_cmd_row(const DeployLogRow& row,
                                            const LowCmd_t& lowcmd,
                                            double ts)
{
    if (!segment_.has_value() || !segment_->leg_cmd.is_open()) {
        return;
    }
    bool first = true;
    auto& out = segment_->leg_cmd;
    append_row_time_fields(out, first, row, ts);
    append_float(out, row.motion_t, first);
    append_str(out, row.phase, first);
    append_str(out, segment_->segment_id, first);
    const auto& cmd_msg = lowcmd.msg_;
    for (const auto& j : leg_mapping_) {
        append_float(out, cmd_msg.motor_cmd()[j.motor_index].q(), first);
    }
    out << '\n';
}

void DeploySegmentLogger::write_leg_policy_row(const DeployLogRow& row, double ts)
{
    if (!segment_.has_value() || !segment_->leg_policy.is_open()) {
        return;
    }
    if (row.policy_step_id < 0 || row.policy_raw.empty()) {
        return;
    }
    if (row.policy_step_id == segment_->last_policy_step_id) {
        return;
    }
    segment_->last_policy_step_id = row.policy_step_id;

    bool first = true;
    auto& out = segment_->leg_policy;
    append_double(out, ts, first);
    append_int(out, row.policy_step_id, first);
    append_float(out, row.motion_t, first);
    append_str(out, row.phase, first);
    append_str(out, segment_->segment_id, first);
    for (int i = 0; i < deploy_helpers::kLegJoints; ++i) {
        const float v = (i < (int)row.policy_raw.size()) ? row.policy_raw[i] : kNaN;
        append_float(out, v, first);
    }
    out << '\n';
}

void DeploySegmentLogger::write_action_motor_row(const DeployLogRow& row,
                                                 const LowCmd_t& lowcmd,
                                                 double ts)
{
    if (!segment_.has_value() || !segment_->action_motor.is_open()) {
        return;
    }
    if (row.policy_step_id < 0) {
        return;
    }
    if (row.policy_step_id == segment_->last_action_motor_policy_step_id) {
        return;
    }
    segment_->last_action_motor_policy_step_id = row.policy_step_id;

    const int n = action_motor_ids_.empty()
        ? static_cast<int>(std::max(row.policy_raw.size(), row.policy_processed.size()))
        : static_cast<int>(action_motor_ids_.size());
    if (n <= 0) {
        return;
    }

    bool first = true;
    auto& out = segment_->action_motor;
    append_double(out, ts, first);
    append_int(out, row.step_id, first);
    append_int(out, row.policy_step_id, first);
    append_float(out, row.motion_t, first);
    append_str(out, row.phase, first);
    append_str(out, segment_->segment_id, first);

    const auto& cmd_msg = lowcmd.msg_;
    for (int i = 0; i < n; ++i) {
        const float raw =
            (i < (int)row.policy_raw.size()) ? row.policy_raw[i] : kNaN;
        const float q_des =
            (i < (int)row.policy_processed.size()) ? row.policy_processed[i] : kNaN;
        const int motor_id =
            (i < (int)action_motor_ids_.size()) ? action_motor_ids_[i] : -1;
        float motor_q = kNaN;
        if (motor_id >= 0 && motor_id < deploy_helpers::kNumJoints) {
            motor_q = cmd_msg.motor_cmd()[motor_id].q();
        }
        append_float(out, raw, first);
        append_float(out, q_des, first);
        append_int(out, motor_id, first);
        append_float(out, motor_q, first);
    }
    out << '\n';
}

void DeploySegmentLogger::write_row(const DeployLogRow& row,
                                    const LowCmd_t& lowcmd,
                                    const LowState_t& lowstate,
                                    TorsoStateSubscriber* torso_sub)
{
    if (!opened_ || !segment_.has_value()) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    note_logger_dt(*segment_);
    write_waist_row(row, lowcmd, lowstate);
    write_pelvis_row(row, lowstate);
    write_torso_row(row, torso_sub);
    write_track_row(row);

    const double ts = now_seconds();
    write_action_motor_row(row, lowcmd, ts);

    maybe_stop_leg_post(0.0);
    if (segment_->legs_open) {
        write_leg_state_row(row, lowstate, ts);
        write_leg_cmd_row(row, lowcmd, ts);
        write_leg_policy_row(row, ts);
        ++segment_->unflushed_rows;
        if (segment_->unflushed_rows >= kLegFlushEveryRows) {
            if (segment_->leg_state.is_open()) segment_->leg_state.flush();
            if (segment_->leg_cmd.is_open()) segment_->leg_cmd.flush();
            if (segment_->leg_policy.is_open()) segment_->leg_policy.flush();
            if (segment_->action_motor.is_open()) segment_->action_motor.flush();
            segment_->unflushed_rows = 0;
        }
    } else if (segment_->action_motor.is_open()) {
        segment_->action_motor.flush();
    }

    ++segment_->rows;
}
