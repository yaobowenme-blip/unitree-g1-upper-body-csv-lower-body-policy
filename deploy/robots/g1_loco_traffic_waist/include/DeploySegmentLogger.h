#pragma once

#include "TorsoStateSubscriber.h"
#include "Types.h"
#include "deploy_helpers.h"

#include <chrono>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

struct DeployLogRow
{
    long step_id = 0;
    std::string fsm_state;
    std::string phase;
    int motion_id = -1;
    std::string motion_name;
    int motion_frame = -1;
    float motion_t = 0.f;
    std::string vel_cmd_source;
    float cmd_vx = 0.f;
    float cmd_vy = 0.f;
    float cmd_yaw = 0.f;
    float act_vx = 0.f;
    float act_vy = 0.f;
    float act_yaw = 0.f;
    std::vector<float> target_q;
    std::vector<float> actual_q;
    std::vector<float> target_csv_q;
    long policy_step_id = -1;
    std::vector<float> policy_raw;
    std::vector<float> policy_processed;  // q_des after scale/offset (+EMA if any)

    // 20260908 验证 waist pitch 的力矩方向
    std::string test_phase = "none";
    float tau_test = 0.f;   

    // 20260909 pitch P-feedback logs
    float theta_ref = 0.f;
    float theta_err = 0.f;
    float tau_raw = 0.f;
    float tau_fb = 0.f;
    float fb_enable = 0.f;  // 建议记 ramp(0..1)；也可另加 bool

    // 20260909 gesture1 waist_pitch feedforward
    float waist_pitch_tau_ff = 0.f;
};

class DeploySegmentLogger
{
public:
    static void append_float(std::ostream& os, float v, bool& first);
    static void append_double(std::ostream& os, double v, bool& first);
    static void append_int(std::ostream& os, long v, bool& first);
    static void append_str(std::ostream& os, const std::string& v, bool& first);

    void open(const std::filesystem::path& session_dir,
              const deploy_helpers::LoggingConfig& cfg);
    void close();
    bool is_open() const { return opened_; }

    void set_leg_mapping(std::vector<deploy_helpers::LegJointDiag> mapping);
    // Map index i in policy action → SDK motor index (from joint_ids_map[joint_ids[i]]).
    void set_action_motor_ids(std::vector<int> motor_ids);

    void on_control_step(bool arm_playing,
                         bool arm_play_started,
                         bool arm_play_ended,
                         const std::string& phase,
                         const std::string& motion_name);

    void write_row(const DeployLogRow& row,
                   const LowCmd_t& lowcmd,
                   const LowState_t& lowstate,
                   TorsoStateSubscriber* torso_sub);

private:
    struct OpenSegment
    {
        std::filesystem::path dir;
        std::string segment_id;
        std::string kind;
        std::string motion_name;
        double start_ts = 0.0;
        long start_step_id = -1;
        bool has_time0 = false;
        double time0_ts = 0.0;  // first logged row timestamp; time_s = ts - time0_ts
        int rows = 0;
        std::ofstream waist;
        std::ofstream pelvis;
        std::ofstream torso;
        std::ofstream track;
        std::ofstream leg_state;
        std::ofstream leg_cmd;
        std::ofstream leg_policy;
        std::ofstream action_motor;
        std::unique_ptr<char[]> leg_state_buf;
        std::unique_ptr<char[]> leg_cmd_buf;
        std::unique_ptr<char[]> leg_policy_buf;
        bool has_torso = false;
        bool legs_open = false;
        int unflushed_rows = 0;
        long last_policy_step_id = -1;
        long last_action_motor_policy_step_id = -1;
        int logger_dt_n = 0;
        double logger_dt_sum_ms = 0.0;
        double logger_dt_max_ms = 0.0;
        std::chrono::steady_clock::time_point last_write_tp{};
        bool has_last_write_tp = false;
    };

    static double now_seconds();

    std::string next_segment_id(const std::string& kind, const std::string& motion_name);
    void open_segment(const std::string& kind, const std::string& motion_name);
    void close_segment();
    void write_segment_index_row(const OpenSegment& seg, double end_ts);
    void write_waist_row(const DeployLogRow& row,
                         const LowCmd_t& lowcmd,
                         const LowState_t& lowstate);
    void write_pelvis_row(const DeployLogRow& row, const LowState_t& lowstate);
    void write_torso_row(const DeployLogRow& row, TorsoStateSubscriber* torso_sub);
    void write_track_row(const DeployLogRow& row);
    void write_leg_state_row(const DeployLogRow& row, const LowState_t& lowstate, double ts);
    void write_leg_cmd_row(const DeployLogRow& row, const LowCmd_t& lowcmd, double ts);
    void write_leg_policy_row(const DeployLogRow& row, double ts);
    void write_action_motor_row(const DeployLogRow& row,
                                const LowCmd_t& lowcmd,
                                double ts);
    void write_leg_config(const std::filesystem::path& dir);
    bool should_open_leg_logs(const std::string& kind) const;
    void open_leg_logs(OpenSegment& seg);
    void close_leg_logs(OpenSegment& seg);
    void maybe_stop_leg_post(double now_s);
    void note_logger_dt(OpenSegment& seg);
    void append_row_time_fields(std::ostream& out,
                                bool& first,
                                const DeployLogRow& row,
                                double ts);

    deploy_helpers::LoggingConfig cfg_;
    std::filesystem::path session_dir_;
    std::mutex mutex_;
    bool opened_ = false;

    std::optional<OpenSegment> segment_;
    int stand_count_ = 0;
    int walk_count_ = 0;
    std::unordered_map<std::string, int> gesture_counts_;

    std::string active_kind_;
    std::string pending_kind_;
    std::chrono::steady_clock::time_point pending_since_{};
    bool has_pending_ = false;

    bool include_target_csv_hold_ = true;
    std::ofstream segments_index_;
    std::vector<deploy_helpers::LegJointDiag> leg_mapping_;
    std::vector<int> action_motor_ids_;
    bool printed_leg_mapping_ = false;
    bool leg_post_active_ = false;
    std::chrono::steady_clock::time_point leg_post_until_{};
};
