#include "FSM/State_RLBase.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include <unordered_map>

namespace isaaclab
{
    // register_observation 键盘速度观测
    REGISTER_OBSERVATION(keyboard_velocity_commands)
    {
        std::string key = FSMState::keyboard->key();
        static auto cfg = env->cfg["commands"]["base_velocity"]["ranges"];

        static std::unordered_map<std::string, std::vector<float>> key_commands={
            {"w", {1.0f, 0.0f, 0.0f}},
            {"s", {-1.0f, 0.0f, 0.0f}},
            {"a", {0.0f, 1.0f, 0.0f}},
            {"d", {0.0f, -1.0f, 0.0f}},
            {"q", {0.0f, 0.0f, 1.0f}},
            {"e", {0.0f, 0.0f, -1.0f}}
        };
        std::vector<float> cmd = {0.0f, 0.0f, 0.0f};
        if (key_commands.find(key) != key_commands.end())
        {
            cmd = key_commands[key];
        }
        return cmd; 
    }
}


State_RLBase::State_RLBase(int state_mode, std::string state_string): FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile(policy_dir/"params"/"deploy.yaml"),
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate)
    );
    env->alg = std::make_unique<isaaclab::OrtRunner>(policy_dir/"exported"/"policy.onnx");

    this->registered_checks.emplace_back(
        std::make_pair(
            [&]()->bool{ return isaaclab::mdp::bad_orientation(env.get(), 1.0); },
            FSMStringMap.right.at("Passive")
        )
    );

}

void State_RLBase::run()
{
    auto action = env->action_manager->processed_actions();
    const auto & ids = env->robot->data.joint_ids_map;
    const auto & q0 = env->robot->data.default_joint_pos;
    
    for(int i(0); i < (int)ids.size(); i++){
        lowcmd->msg_.motor_cmd()[(int)ids[i]].q()=q0[i];
    }


    for(int i(0); i < (int)action.size(); i++) {
        lowcmd->msg_.motor_cmd()[(int)ids[i]].q()= action[i];
    }
}