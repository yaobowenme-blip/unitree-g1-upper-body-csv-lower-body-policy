#pragma once  // 防止头文件重复包含

#include "unitree/dds_wrapper/robots/g1/g1.h"
#include "unitree/dds_wrapper/robots/go2/go2.h"  // 引入这个 是为了使用 go2::shutdown()

using LowCmd_t = unitree::robot::g1::publisher::LowCmd;
using LowState_t = unitree::robot::g1::subscription::LowState;


