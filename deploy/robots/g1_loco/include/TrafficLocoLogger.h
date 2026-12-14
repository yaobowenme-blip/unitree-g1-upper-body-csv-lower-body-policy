#pragma once

#include "Types.h"
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct TrafficLocoLogSnapshot
{
    long step_id = 0;
    std::unordered_map<std::string, std::vector<float>> obs_terms;
    std::vector<float> policy_raw;
    std::vector<float> policy_processed;
    std::string fsm_state = "TrafficLoco";
    std::string arm_phase;
    std::string arm_motion_name;
};

class TrafficLocoLogger
{
public:
    static constexpr int kBodyJoints = 29;
    static constexpr int kLegJoints = 12;
    static constexpr int kWaistYaw = 12;
    static constexpr int kWaistRoll = 13;
    static constexpr int kWaistPitch = 14;
    static constexpr int kArmBegin = 15;
    static constexpr int kArmDof = 14;

    void open(const std::filesystem::path& dir,
              const std::unordered_map<std::string, std::vector<std::string>>& obs_term_names,
              const std::string& session_prefix = "traffic_loco");
    void close();
    bool is_open() const { return opened_; }
    const std::filesystem::path& session_dir() const { return session_dir_; }

    void write_row(const TrafficLocoLogSnapshot& snapshot,
                   const LowCmd_t& lowcmd,
                   const LowState_t& lowstate);

    static void append_csv_value(std::ostream& os, const std::string& value, bool& first);
    static void append_csv_float(std::ostream& os, float value, bool& first);
    static void append_csv_int(std::ostream& os, long long value, bool& first);
    static void append_csv_uint(std::ostream& os, unsigned long long value, bool& first);

private:
    struct CsvStream
    {
        std::ofstream file;
        bool header_written = false;
    };

    CsvStream& stream(const std::string& name);
    void open_stream(const std::string& name, const std::string& header_line);
    void write_meta_row(float timestamp, const TrafficLocoLogSnapshot& snapshot);
    void write_policy_row(float timestamp, const TrafficLocoLogSnapshot& snapshot,
                          const LowCmd_t& lowcmd, const LowState_t& lowstate);
    void write_cmd_legs_row(float timestamp, long step_id, const LowCmd_t& lowcmd);
    void write_cmd_body_row(float timestamp, long step_id, const LowCmd_t& lowcmd);
    void write_state_legs_row(float timestamp, long step_id, const LowState_t& lowstate);
    void write_state_waist_row(float timestamp, long step_id,
                               const LowCmd_t& lowcmd, const LowState_t& lowstate);
    void write_state_arms_row(float timestamp, long step_id,
                              const LowCmd_t& lowcmd, const LowState_t& lowstate);
    void write_imu_row(float timestamp, long step_id, const LowState_t& lowstate);
    void write_obs_row(float timestamp, const TrafficLocoLogSnapshot& snapshot);
    void write_obs_header(const TrafficLocoLogSnapshot& snapshot);

    std::filesystem::path session_dir_;
    std::mutex mutex_;
    bool opened_ = false;
    std::vector<std::string> obs_term_order_;
    std::vector<std::string> obs_columns_;
    std::unordered_map<std::string, CsvStream> streams_;
};
