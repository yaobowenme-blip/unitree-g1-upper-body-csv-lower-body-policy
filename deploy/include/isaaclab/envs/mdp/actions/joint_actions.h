// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include <eigen3/Eigen/Dense>
#include <yaml-cpp/yaml.h>
#include "isaaclab/envs/manager_based_rl_env.h"
#include "isaaclab/manager/action_manager.h"

namespace isaaclab
{

class JointAction : public ActionTerm
{
public:
    JointAction(YAML::Node cfg, ManagerBasedRLEnv* env)
    :ActionTerm(cfg, env)
    {
        if(cfg["joint_ids"].IsNull()) {
            _action_dim = env->robot->data.joint_ids_map.size();
        } else {
            _joint_ids = cfg["joint_ids"].as<std::vector<int>>();
            _action_dim = _joint_ids.size();
        }
        _raw_actions.resize(_action_dim, 0.0f);
        _processed_actions.resize(_action_dim, 0.0f);
        _ema_actions.resize(_action_dim, 0.0f);
        if(!cfg["scale"].IsNull()) {
            _scale = cfg["scale"].as<std::vector<float>>();
        }
        if(!cfg["offset"].IsNull()) {
            _offset = cfg["offset"].as<std::vector<float>>();
        }
        if(!cfg["clip"].IsNull()) {
            _clip = cfg["clip"].as<std::vector<std::vector<float> >>();
        }
        // Deploy 1st-order EMA on policy action before scale/offset.
        // a_f = (1-α) a_f + α a. Used only when action_ema_enable is true (or
        // omitted) AND α>0. last_action obs uses action_manager->action()
        // (unfiltered). raw_actions() stays unfiltered; processed uses filter.
        if (cfg["action_ema_enable"] && !cfg["action_ema_enable"].IsNull()) {
            _ema_enable = cfg["action_ema_enable"].as<bool>();
        }
        if (cfg["action_ema_alpha"] && !cfg["action_ema_alpha"].IsNull()) {
            _ema_alpha = cfg["action_ema_alpha"].as<float>();
        }
    }

    virtual void process_actions(std::vector<float> actions)
    {
        // Always keep network output unfiltered for raw_actions() / logging.
        _raw_actions = actions;

        const bool use_ema = _ema_enable && (_ema_alpha > 0.0f);
        const std::vector<float>* src = &_raw_actions;
        if (use_ema) {
            if (!_ema_initialized) {
                _ema_actions = actions;
                _ema_initialized = true;
            } else {
                const float one_minus = 1.0f - _ema_alpha;
                for (int i = 0; i < _action_dim; ++i) {
                    _ema_actions[i] = one_minus * _ema_actions[i] + _ema_alpha * actions[i];
                }
            }
            src = &_ema_actions;
        }

        for(int i(0); i<_action_dim; ++i)
        {
            if(!_scale.empty()) {
                _processed_actions[i] = (*src)[i] * _scale[i];
            } else {
                _processed_actions[i] = (*src)[i];
            }
            if(!_offset.empty()) {
                _processed_actions[i] += _offset[i];
            }
        }
        if(!_clip.empty())
        {
            for(int i(0); i<_action_dim; ++i) {
                _processed_actions[i] = std::clamp(_processed_actions[i], _clip[i][0], _clip[i][1]);
            }
        }
    }


    int action_dim() 
    {
        return _action_dim;
    }

    std::vector<float> raw_actions() 
    {
        return _raw_actions;
    }
    
    std::vector<float> processed_actions() 
    {
        return _processed_actions;
    }

    void reset()
    {
        _raw_actions.assign(_action_dim, 0.0f);
        _processed_actions.assign(_action_dim, 0.0f);
        _ema_actions.assign(_action_dim, 0.0f);
        _ema_initialized = false;
    }

protected:
    int _action_dim;
    std::vector<int> _joint_ids;

    std::vector<float> _raw_actions;
    std::vector<float> _processed_actions;
    std::vector<float> _ema_actions;

    std::vector<float> _scale;
    std::vector<float> _offset;
    std::vector<std::vector<float> > _clip;

    bool _ema_enable = true;  // when true, α>0 enables filter (g1_loco_traffic compatible)
    float _ema_alpha = 0.0f;
    bool _ema_initialized = false;
};


class JointPositionAction : public JointAction
{
public:
    JointPositionAction(YAML::Node cfg, ManagerBasedRLEnv* env)
    :JointAction(cfg, env)
    {
    }
};

class JointVelocityAction : public JointAction
{
public:
    JointVelocityAction(YAML::Node cfg, ManagerBasedRLEnv* env)
    :JointAction(cfg, env)
    {
    }
};

REGISTER_ACTION(JointPositionAction);
REGISTER_ACTION(JointVelocityAction);

};