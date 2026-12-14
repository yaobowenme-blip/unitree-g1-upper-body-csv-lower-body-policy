#pragma once

#include <unitree/dds_wrapper/common/Subscription.h>
#include <unitree/idl/hg/IMUState_.hpp>

#include <mutex>
#include <string>

/// Subscribe to simulate-published rt/torso_state (IMUState_, quat + rpy only).
class TorsoStateSubscriber
    : public unitree::robot::SubscriptionBase<unitree_hg::msg::dds_::IMUState_>
{
public:
    explicit TorsoStateSubscriber(const std::string& topic = "rt/torso_state")
        : SubscriptionBase<MsgType>(topic)
    {
        set_timeout_ms(500);
    }

    bool is_available() { return !isTimeout(); }

    void copy_latest(unitree_hg::msg::dds_::IMUState_& out)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        out = msg_;
    }
};
