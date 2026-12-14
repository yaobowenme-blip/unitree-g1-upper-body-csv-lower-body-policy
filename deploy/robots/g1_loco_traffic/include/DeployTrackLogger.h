#pragma once

#include "Types.h"
#include "deploy_helpers.h"

#include <fstream>
#include <mutex>
#include <string>

class DeployTrackLogger
{
public:
    void open(const std::filesystem::path& session_dir,
              const deploy_helpers::LoggingConfig& cfg,
              bool include_target_csv_hold);
    void close();
    bool is_open() const { return opened_; }

    void write_row(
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
        const std::vector<float>& target_csv_q);

private:
    static void append_float(std::ostream& os, float v, bool& first);
    static void append_int(std::ostream& os, long v, bool& first);
    static void append_str(std::ostream& os, const std::string& v, bool& first);
    static std::string header(bool include_target_csv_hold);

    std::mutex mutex_;
    bool opened_ = false;
    bool include_target_csv_hold_ = true;
    std::ofstream track_;
    long rows_ = 0;
};
