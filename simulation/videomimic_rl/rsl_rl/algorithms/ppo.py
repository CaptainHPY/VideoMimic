# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import os
import torch.nn.functional as F
from contextlib import nullcontext

from rsl_rl.modules import ActorCritic, LatentStyleDiscriminator, MotionStyleDiscriminator
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils.jit import try_load_jit_model

class PPO:
    actor_critic: ActorCritic

    def __init__(
        self,
        actor_critic,
        num_learning_epochs=1,
        num_mini_batches=1,
        clip_param=0.2,
        gamma=0.998,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.0,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        device="cpu",
        multi_gpu=False,
        multi_gpu_rank=0,
        multi_gpu_size=-1,
        bc_loss_coef=0.0,
        bounds_loss_coef=0.0,
        clip_actions_threshold=100.0, # N.B. clipping isnt actually applied but used for bounds loss and teacher action clipping
        policy_to_clone=None,
        clip_teacher_actions=False,
        take_teacher_actions=False,
        use_multi_teacher=False,
        multi_teacher_select_obs_var='teacher_checkpoint_index',
        switch_to_rl_after=-1,
        use_discriminator=False,
        discriminator_sequence_length=8,
        discriminator_hidden_dim=256,
        discriminator_num_heads=4,
        discriminator_num_layers=2,
        discriminator_learning_rate=None,
        discriminator_updates_per_iter=1,
        discriminator_update_interval=1,
        discriminator_r1_coef=10.0,
        discriminator_style_ce_coef=1.0,
        discriminator_style_margin_coef=1.0,
        discriminator_style_margin=0.2,
        discriminator_style_update_interval=1,
        discriminator_style_validation_modulus=5,
        discriminator_reward_start_coef=0.0,
        discriminator_reward_coef=0.0,
        discriminator_realism_reward_coef=0.0,
        discriminator_reward_warmup_steps=0,
        discriminator_reward_min_real_accuracy=0.0,
        discriminator_reward_min_style_accuracy=0.0,
        discriminator_reward_min_style_margin=0.0,
        discriminator_reward_ramp_steps=0,
        discriminator_recon_coef=0.0,
        discriminator_cycle_content_coef=0.0,
        discriminator_cycle_style_coef=0.0,
        discriminator_max_sequence_length=64,
        use_real_only_style_classifier=False,
        real_only_style_classifier_learning_rate=1e-5,
        real_only_style_classifier_update_interval=4,
        real_only_style_classifier_validation_modulus=5,
        auxiliary_action_reconstruction_loss_coef=0.0,
        action_reconstruction_teacher_path=None,
        auxiliary_motion_residual_batch_size=1024,
        auxiliary_recon_loss_coef=0.0,
        auxiliary_cycle_content_loss_coef=0.0,
        auxiliary_cycle_style_loss_coef=0.0,
        auxiliary_style_consistency_loss_coef=0.0,
        auxiliary_style_contrastive_loss_coef=0.0,
        auxiliary_style_contrastive_temperature=0.1,
        auxiliary_style_contrastive_anchor_margin=0.2,
        auxiliary_style_contrastive_target_attraction_coef=0.0,
        auxiliary_style_contrastive_residual_norm_coef=0.0,
        auxiliary_style_reference_supcon_coef=0.0,
        auxiliary_motion_residual_contrastive_loss_coef=0.0,
        auxiliary_motion_residual_contrastive_temperature=0.1,
        auxiliary_motion_residual_positive_distance_coef=0.1,
        auxiliary_motion_residual_target_attraction_coef=0.0,
        auxiliary_motion_residual_anchor_margin_coef=0.0,
        auxiliary_motion_residual_anchor_margin=0.2,
        auxiliary_motion_residual_norm_coef=0.0,
        auxiliary_motion_residual_adaptive_gradient_ratio=0.0,
        auxiliary_motion_residual_plateau_accuracy_threshold=0.3,
        auxiliary_motion_residual_plateau_margin_threshold=0.0,
        auxiliary_motion_residual_adaptive_max_coef=0.3,
        auxiliary_motion_residual_adaptive_smoothing=0.5,
        auxiliary_style_contrastive_adaptive_gradient_ratio=0.0,
        auxiliary_style_contrastive_plateau_accuracy_threshold=0.3,
        auxiliary_style_contrastive_plateau_margin_threshold=0.0,
        auxiliary_style_contrastive_adaptive_max_coef=0.5,
        auxiliary_style_contrastive_adaptive_smoothing=0.5,
        auxiliary_style_norm_loss_coef=0.0,
        style_gradient_monitor_interval=0,
        use_latent_discriminator=False,
        latent_discriminator_hidden_dim=256,
        latent_discriminator_learning_rate=1e-5,
        latent_discriminator_update_interval=1,
        latent_aux_adversarial_coef=0.0,
        latent_discriminator_warmup_steps=500,
        latent_aux_adversarial_ramp_steps=500,
    ):

        self.device = device
        self.multi_gpu = multi_gpu
        self.multi_gpu_rank = multi_gpu_rank
        self.multi_gpu_size = multi_gpu_size

        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate

        # PPO components
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None # initialized later
        if hasattr(self.actor_critic, "get_optimizer_param_groups"):
            self.optimizer = optim.Adam(self.actor_critic.get_optimizer_param_groups(learning_rate))
        else:
            self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss

        self.clip_actions_threshold = clip_actions_threshold
        self.bounds_loss_coef = bounds_loss_coef

        self.bc_loss_coef = bc_loss_coef
        self.bc_policy_loaded = False
        # set to true to prevent different generator loops
        self.has_teacher_actions = True #self.bc_loss_coef > 0.0
        self.actor_loss_mul = 1.0 - self.bc_loss_coef
        self.policy_to_clone = policy_to_clone
        self.clip_teacher_actions = clip_teacher_actions
        self.take_teacher_actions = take_teacher_actions
        self.use_multi_teacher = use_multi_teacher
        self.multi_teacher_select_obs_var = multi_teacher_select_obs_var
        self.switch_to_rl_after = switch_to_rl_after

        self.use_discriminator = bool(use_discriminator)
        self.discriminator_sequence_length = int(discriminator_sequence_length)
        self.discriminator_hidden_dim = int(discriminator_hidden_dim)
        self.discriminator_num_heads = int(discriminator_num_heads)
        self.discriminator_num_layers = int(discriminator_num_layers)
        self.discriminator_learning_rate = learning_rate if discriminator_learning_rate is None else discriminator_learning_rate
        self.discriminator_updates_per_iter = int(discriminator_updates_per_iter)
        self.discriminator_update_interval = int(discriminator_update_interval)
        if self.discriminator_update_interval <= 0:
            raise ValueError("discriminator_update_interval must be positive")
        self.discriminator_r1_coef = float(discriminator_r1_coef)
        self.discriminator_style_ce_coef = float(discriminator_style_ce_coef)
        self.discriminator_style_margin_coef = float(
            discriminator_style_margin_coef
        )
        self.discriminator_style_margin = float(discriminator_style_margin)
        self.discriminator_style_update_interval = int(
            discriminator_style_update_interval
        )
        self.discriminator_style_validation_modulus = int(
            discriminator_style_validation_modulus
        )
        if (
            self.discriminator_style_ce_coef < 0.0
            or self.discriminator_style_margin_coef < 0.0
            or self.discriminator_style_margin < 0.0
        ):
            raise ValueError("discriminator style loss settings must be non-negative")
        if self.discriminator_style_update_interval <= 0:
            raise ValueError("discriminator_style_update_interval must be positive")
        if self.discriminator_style_validation_modulus < 2:
            raise ValueError(
                "discriminator_style_validation_modulus must be at least 2"
            )
        self.discriminator_reward_start_coef = float(
            discriminator_reward_start_coef
        )
        self.discriminator_reward_coef = float(discriminator_reward_coef)
        self.discriminator_realism_reward_coef = float(
            discriminator_realism_reward_coef
        )
        if (
            self.discriminator_reward_start_coef < 0.0
            or self.discriminator_reward_coef < 0.0
            or self.discriminator_realism_reward_coef < 0.0
        ):
            raise ValueError("discriminator reward coefficients must be non-negative")
        self.discriminator_reward_warmup_steps = int(
            discriminator_reward_warmup_steps
        )
        self.discriminator_reward_min_real_accuracy = float(
            discriminator_reward_min_real_accuracy
        )
        self.discriminator_reward_min_style_accuracy = float(
            discriminator_reward_min_style_accuracy
        )
        self.discriminator_reward_min_style_margin = float(
            discriminator_reward_min_style_margin
        )
        if self.discriminator_reward_warmup_steps < 0:
            raise ValueError("discriminator_reward_warmup_steps must be non-negative")
        if not 0.0 <= self.discriminator_reward_min_real_accuracy <= 1.0:
            raise ValueError(
                "discriminator_reward_min_real_accuracy must be in [0, 1]"
            )
        if not 0.0 <= self.discriminator_reward_min_style_accuracy <= 1.0:
            raise ValueError(
                "discriminator_reward_min_style_accuracy must be in [0, 1]"
            )
        self.discriminator_reward_ramp_steps = int(
            discriminator_reward_ramp_steps
        )
        if self.discriminator_reward_ramp_steps < 0:
            raise ValueError("discriminator_reward_ramp_steps must be non-negative")
        self.discriminator_recon_coef = float(discriminator_recon_coef)
        self.discriminator_cycle_content_coef = float(discriminator_cycle_content_coef)
        self.discriminator_cycle_style_coef = float(discriminator_cycle_style_coef)
        self.discriminator_max_sequence_length = int(discriminator_max_sequence_length)
        self.discriminator = None
        self.discriminator_optimizer = None
        self._discriminator_has_been_updated = False
        self._discriminator_synced = False
        self._discriminator_training_start_iteration = None
        self._discriminator_reward_start_iteration = None
        self.last_discriminator_stats = {}
        self._warned_missing_discriminator_reward_fields = set()
        # This probe is deliberately independent from the adversarial D and
        # actor.  It answers whether real reference motion alone contains
        # enough information to predict the filename-derived style label.
        self.use_real_only_style_classifier = bool(
            use_real_only_style_classifier
        )
        self.real_only_style_classifier_learning_rate = float(
            real_only_style_classifier_learning_rate
        )
        self.real_only_style_classifier_update_interval = int(
            real_only_style_classifier_update_interval
        )
        self.real_only_style_classifier_validation_modulus = int(
            real_only_style_classifier_validation_modulus
        )
        if self.real_only_style_classifier_learning_rate <= 0.0:
            raise ValueError(
                "real_only_style_classifier_learning_rate must be positive"
            )
        if self.real_only_style_classifier_update_interval <= 0:
            raise ValueError(
                "real_only_style_classifier_update_interval must be positive"
            )
        if self.real_only_style_classifier_validation_modulus < 2:
            raise ValueError(
                "real_only_style_classifier_validation_modulus must be at least 2"
            )
        self.real_only_style_classifier = None
        self.real_only_style_classifier_optimizer = None
        self._real_only_style_classifier_has_been_updated = False
        self._real_only_style_classifier_synced = False
        self.last_real_only_style_classifier_stats = {}
        self.auxiliary_action_reconstruction_loss_coef = float(auxiliary_action_reconstruction_loss_coef)
        self.auxiliary_motion_residual_batch_size = int(auxiliary_motion_residual_batch_size)
        self.action_reconstruction_teacher_path = action_reconstruction_teacher_path
        self.action_reconstruction_teacher = None
        if self.auxiliary_action_reconstruction_loss_coef < 0:
            raise ValueError("auxiliary_action_reconstruction_loss_coef must be non-negative")
        if self.auxiliary_motion_residual_batch_size <= 0:
            raise ValueError("auxiliary_motion_residual_batch_size must be positive")
        if self.auxiliary_action_reconstruction_loss_coef > 0 and not action_reconstruction_teacher_path:
            raise ValueError("Action reconstruction requires a frozen Stage-2 teacher checkpoint path")
        self.auxiliary_recon_loss_coef = float(auxiliary_recon_loss_coef)
        self.auxiliary_cycle_content_loss_coef = float(auxiliary_cycle_content_loss_coef)
        self.auxiliary_cycle_style_loss_coef = float(auxiliary_cycle_style_loss_coef)
        self.auxiliary_style_consistency_loss_coef = float(auxiliary_style_consistency_loss_coef)
        self.auxiliary_style_contrastive_loss_coef = float(auxiliary_style_contrastive_loss_coef)
        self.auxiliary_style_contrastive_temperature = float(auxiliary_style_contrastive_temperature)
        self.auxiliary_style_contrastive_anchor_margin = float(
            auxiliary_style_contrastive_anchor_margin
        )
        self.auxiliary_style_contrastive_target_attraction_coef = float(
            auxiliary_style_contrastive_target_attraction_coef
        )
        self.auxiliary_style_contrastive_residual_norm_coef = float(
            auxiliary_style_contrastive_residual_norm_coef
        )
        self.auxiliary_style_reference_supcon_coef = float(
            auxiliary_style_reference_supcon_coef
        )
        self.auxiliary_motion_residual_contrastive_loss_coef = float(
            auxiliary_motion_residual_contrastive_loss_coef
        )
        self.auxiliary_motion_residual_contrastive_temperature = float(
            auxiliary_motion_residual_contrastive_temperature
        )
        self.auxiliary_motion_residual_positive_distance_coef = float(
            auxiliary_motion_residual_positive_distance_coef
        )
        self.auxiliary_style_contrastive_adaptive_gradient_ratio = float(
            auxiliary_style_contrastive_adaptive_gradient_ratio
        )
        self.auxiliary_style_contrastive_plateau_accuracy_threshold = float(
            auxiliary_style_contrastive_plateau_accuracy_threshold
        )
        self.auxiliary_style_contrastive_plateau_margin_threshold = float(
            auxiliary_style_contrastive_plateau_margin_threshold
        )
        self.auxiliary_style_contrastive_adaptive_max_coef = float(
            auxiliary_style_contrastive_adaptive_max_coef
        )
        self.auxiliary_style_contrastive_adaptive_smoothing = float(
            auxiliary_style_contrastive_adaptive_smoothing
        )
        self.auxiliary_style_norm_loss_coef = float(auxiliary_style_norm_loss_coef)
        self.auxiliary_motion_residual_target_attraction_coef = float(auxiliary_motion_residual_target_attraction_coef)
        self.auxiliary_motion_residual_anchor_margin_coef = float(auxiliary_motion_residual_anchor_margin_coef)
        self.auxiliary_motion_residual_anchor_margin = float(auxiliary_motion_residual_anchor_margin)
        self.auxiliary_motion_residual_norm_coef = float(auxiliary_motion_residual_norm_coef)
        self.auxiliary_motion_residual_adaptive_gradient_ratio = float(auxiliary_motion_residual_adaptive_gradient_ratio)
        self.auxiliary_motion_residual_plateau_accuracy_threshold = float(auxiliary_motion_residual_plateau_accuracy_threshold)
        self.auxiliary_motion_residual_plateau_margin_threshold = float(auxiliary_motion_residual_plateau_margin_threshold)
        self.auxiliary_motion_residual_adaptive_max_coef = float(auxiliary_motion_residual_adaptive_max_coef)
        self.auxiliary_motion_residual_adaptive_smoothing = float(auxiliary_motion_residual_adaptive_smoothing)
        self._effective_motion_contrastive_loss_coef = self.auxiliary_motion_residual_contrastive_loss_coef
        self._motion_contrastive_plateau_active = False
        self.style_gradient_monitor_interval = int(style_gradient_monitor_interval)
        for name in ('target_attraction_coef', 'anchor_margin_coef', 'anchor_margin',
                     'norm_coef', 'adaptive_gradient_ratio', 'adaptive_max_coef'):
            value = getattr(self, 'auxiliary_motion_residual_' + name)
            if not torch.isfinite(torch.tensor(value)) or value < 0:
                raise ValueError('auxiliary_motion_residual_' + name + ' must be finite and non-negative')
        if not 0 <= self.auxiliary_motion_residual_plateau_accuracy_threshold <= 1:
            raise ValueError('Motion plateau accuracy threshold must be in [0, 1]')
        if not 0 <= self.auxiliary_motion_residual_adaptive_smoothing < 1:
            raise ValueError('Motion adaptive smoothing must be in [0, 1)')
        if not torch.isfinite(torch.tensor(self.auxiliary_motion_residual_plateau_margin_threshold)):
            raise ValueError('Motion plateau margin threshold must be finite')
        if self.auxiliary_motion_residual_adaptive_gradient_ratio > 0:
            if self.style_gradient_monitor_interval <= 0:
                raise ValueError('Motion adaptive weighting requires gradient monitoring')
            if self.auxiliary_motion_residual_adaptive_max_coef < self.auxiliary_motion_residual_contrastive_loss_coef:
                raise ValueError('Motion adaptive maximum must be at least the base coefficient')
        if self.auxiliary_style_contrastive_temperature <= 0.0:
            raise ValueError("auxiliary_style_contrastive_temperature must be positive")
        if self.auxiliary_style_contrastive_anchor_margin < 0.0:
            raise ValueError(
                "auxiliary_style_contrastive_anchor_margin must be non-negative"
            )
        for name, value in (
            (
                "auxiliary_style_contrastive_target_attraction_coef",
                self.auxiliary_style_contrastive_target_attraction_coef,
            ),
            (
                "auxiliary_style_contrastive_residual_norm_coef",
                self.auxiliary_style_contrastive_residual_norm_coef,
            ),
            (
                "auxiliary_style_reference_supcon_coef",
                self.auxiliary_style_reference_supcon_coef,
            ),
            (
                "auxiliary_motion_residual_contrastive_loss_coef",
                self.auxiliary_motion_residual_contrastive_loss_coef,
            ),
            (
                "auxiliary_motion_residual_positive_distance_coef",
                self.auxiliary_motion_residual_positive_distance_coef,
            ),
            (
                "auxiliary_style_contrastive_adaptive_gradient_ratio",
                self.auxiliary_style_contrastive_adaptive_gradient_ratio,
            ),
        ):
            if value < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.auxiliary_motion_residual_contrastive_temperature <= 0.0:
            raise ValueError(
                "auxiliary_motion_residual_contrastive_temperature must be positive"
            )
        if not 0.0 <= self.auxiliary_style_contrastive_plateau_accuracy_threshold <= 1.0:
            raise ValueError(
                "auxiliary_style_contrastive_plateau_accuracy_threshold must be in [0, 1]"
            )
        if (
            self.auxiliary_style_contrastive_adaptive_gradient_ratio > 0.0
            and
            self.auxiliary_style_contrastive_adaptive_max_coef
            < self.auxiliary_style_contrastive_loss_coef
        ):
            raise ValueError(
                "auxiliary_style_contrastive_adaptive_max_coef must be at least "
                "auxiliary_style_contrastive_loss_coef"
            )
        if not 0.0 <= self.auxiliary_style_contrastive_adaptive_smoothing < 1.0:
            raise ValueError(
                "auxiliary_style_contrastive_adaptive_smoothing must be in [0, 1)"
            )
        if (
            self.auxiliary_style_contrastive_adaptive_gradient_ratio > 0.0
            and self.style_gradient_monitor_interval <= 0
        ):
            raise ValueError(
                "adaptive style contrastive balancing requires "
                "style_gradient_monitor_interval > 0"
            )
        if self.style_gradient_monitor_interval < 0:
            raise ValueError("style_gradient_monitor_interval must be non-negative")
        self.last_auxiliary_loss_stats = {}
        self._effective_style_contrastive_loss_coef = (
            self.auxiliary_style_contrastive_loss_coef
        )
        self._style_contrastive_plateau_active = False
        self.use_latent_discriminator = bool(use_latent_discriminator)
        self.latent_discriminator_hidden_dim = int(latent_discriminator_hidden_dim)
        self.latent_discriminator_learning_rate = float(latent_discriminator_learning_rate)
        self.latent_discriminator_update_interval = int(latent_discriminator_update_interval)
        self.latent_aux_adversarial_coef = float(latent_aux_adversarial_coef)
        self.latent_discriminator_warmup_steps = int(latent_discriminator_warmup_steps)
        self.latent_aux_adversarial_ramp_steps = int(latent_aux_adversarial_ramp_steps)
        if self.latent_discriminator_update_interval <= 0:
            raise ValueError("latent_discriminator_update_interval must be positive")
        if self.latent_discriminator_warmup_steps < 0:
            raise ValueError("latent_discriminator_warmup_steps must be non-negative")
        if self.latent_aux_adversarial_ramp_steps < 0:
            raise ValueError("latent_aux_adversarial_ramp_steps must be non-negative")
        self.latent_discriminator = None
        self.latent_discriminator_optimizer = None
        self._latent_discriminator_synced = False
        self._latent_discriminator_minibatch_step = 0
        self._latent_stage2_start_iteration = None
        self._latent_stage2_iteration = 0
        self.last_latent_discriminator_stats = {}
        self.last_style_sensitivity_stats = {}
        self.last_style_gradient_stats = {}

        if self.bc_loss_coef > 0.0 or self.switch_to_rl_after > 0 and self.policy_to_clone is not None:
            if self.use_multi_teacher:
                self.load_teachers(self.policy_to_clone)
            else:
                self.bc_policy = self.load_policy_to_clone(self.policy_to_clone)
                self.bc_policy_loaded = True
        elif (self.bc_loss_coef > 0.0 or self.switch_to_rl_after > 0) and self.policy_to_clone is None:
            raise ValueError('policy_to_clone must be provided if bc_loss_coef > 0.0')

    def _load_action_reconstruction_teacher(self):
        if self.action_reconstruction_teacher is not None:
            return
        checkpoint = torch.load(self.action_reconstruction_teacher_path, map_location="cpu")
        if "policy_cfg" not in checkpoint:
            raise ValueError("Action reconstruction teacher checkpoint must contain policy_cfg")
        policy_cfg = dict(checkpoint["policy_cfg"])
        if int(policy_cfg.get("stage", 1)) != 1:
            raise ValueError("Action reconstruction requires a content-only Stage-2 (internal stage=1) checkpoint")
        teacher = ActorCritic(
            self.actor_critic.env_obs_shapes, self.actor_critic.env_num_actions, **policy_cfg
        )
        teacher.load_state_dict(checkpoint["model_state_dict"], strict=True)
        teacher.requires_grad_(False)
        teacher.eval()
        teacher._set_generated_feature_contribution_recording(False)
        self.action_reconstruction_teacher = teacher.to(self.device)

    def _sync_optimizer_learning_rates(self, current_learning_iteration):
        lr_scales = {}
        if hasattr(self.actor_critic, "get_optimizer_lr_scales"):
            lr_scales = self.actor_critic.get_optimizer_lr_scales(current_learning_iteration)
        elif hasattr(self.actor_critic, "get_style_lr_scale"):
            lr_scales["style"] = self.actor_critic.get_style_lr_scale(current_learning_iteration)

        for param_group in self.optimizer.param_groups:
            group_name = param_group.get("name", "base")
            param_group["lr"] = self.learning_rate * lr_scales.get(group_name, 1.0)

    def init_storage(self, num_envs, num_transitions_per_env, obs_shapes, action_shape):
        self.storage = RolloutStorage(num_envs, num_transitions_per_env, obs_shapes, action_shape, has_teacher_actions=self.has_teacher_actions, device=self.device)

    def test_mode(self):
        self.actor_critic.test()
    
    def train_mode(self):
        self.actor_critic.train()

    # def act(self, obs, critic_obs):
    def act(self, obs, auxiliary_observations=None):
        if self.actor_critic.is_recurrent:
            self.transition.hidden_states = self.actor_critic.get_hidden_states()
        # Compute the actions and values
        self.transition.actions = self.actor_critic.act(obs).detach()
        self.transition.values = self.actor_critic.evaluate(obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs and critic_obs before env.step()
        self.transition.observations = obs
        # Auxiliary conditions/labels must describe the same pre-action state.
        # env.step() replaces these with the next frame (possibly a reset frame).
        if auxiliary_observations is not None:
            self.transition.auxiliary_observations = {
                key: value.detach().to(self.device).clone()
                for key, value in auxiliary_observations.items()
            }

        actions_to_take = self.transition.actions

        if self.bc_loss_coef > 0.0 and self.bc_policy_loaded:
            self.transition.teacher_actions = self.get_teacher_actions(obs).detach()
            # disabled teacher value calculation for now
            self.transition.teacher_values = torch.zeros_like(self.transition.values)
            if self.take_teacher_actions:
                actions_to_take = self.transition.teacher_actions
            # actions_to_take = self.transition.teacher_actions * self.teacher_actions_mask + actions_to_take * (1-self.teacher_actions_mask)
        elif self.has_teacher_actions:
            self.transition.teacher_actions = torch.zeros_like(self.transition.actions)
            self.transition.teacher_values = torch.zeros_like(self.transition.values)
    

        return actions_to_take
    
    def process_env_step(self, rewards, dones, infos):
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        # Bootstrapping on time outs
        if 'time_outs' in infos:
            self.transition.rewards += self.gamma * torch.squeeze(self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device), 1)
        if 'discriminator' in infos:
            discriminator_observations = {
                key: value.to(self.device) for key, value in infos['discriminator'].items()
            }
            if (
                (self.discriminator_recon_coef != 0.0
                 or self.discriminator_cycle_content_coef != 0.0
                 or self.discriminator_cycle_style_coef != 0.0)
                and hasattr(self.actor_critic, "get_discriminator_counterfactual_observations")
            ):
                counterfactual_observations = self.actor_critic.get_discriminator_counterfactual_observations(
                    self.transition.observations
                )
                for key, value in counterfactual_observations.items():
                    discriminator_observations[key] = value.to(self.device)
            self.transition.discriminator_observations = discriminator_observations
        if 'auxiliary' in infos and self.transition.auxiliary_observations is None:
            self.transition.auxiliary_observations = {
                key: value.to(self.device) for key, value in infos['auxiliary'].items()
            }

        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)
        if self.bc_policy_loaded:
            self.reset_teacher(dones)

    
    def compute_returns(self, last_obs, current_learning_iteration=0):
        self._update_real_only_style_classifier(current_learning_iteration)
        self._update_discriminator(current_learning_iteration)
        self._add_discriminator_rewards(current_learning_iteration)
        with torch.no_grad():
            last_values= self.actor_critic.evaluate(last_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    @staticmethod
    def _adv_loss(logits, target):
        targets = torch.full_like(logits, fill_value=float(target))
        return F.binary_cross_entropy_with_logits(logits, targets)

    @staticmethod
    def _r1_reg(d_out, x_in):
        batch_size = x_in.size(0)
        grad_dout = torch.autograd.grad(
            outputs=d_out.sum(),
            inputs=x_in,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        return 0.5 * grad_dout.pow(2).view(batch_size, -1).sum(1).mean(0)

    def _discriminator_attention_context(self):
        if self.discriminator_r1_coef <= 0.0 or not torch.cuda.is_available():
            return nullcontext()

        cuda_backends = getattr(torch.backends, "cuda", None)
        sdp_kernel = getattr(cuda_backends, "sdp_kernel", None) if cuda_backends is not None else None
        if sdp_kernel is None:
            return nullcontext()

        return sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False)

    def _warn_missing_discriminator_reward_field(self, field_group, field_names):
        if field_group in self._warned_missing_discriminator_reward_fields:
            return
        self._warned_missing_discriminator_reward_fields.add(field_group)
        print(
            f"[PPO] Skipping discriminator {field_group} reward because none of these "
            f"rollout fields are available: {list(field_names)}"
        )

    @staticmethod
    def _get_first_available(discriminator_sequences, field_names):
        for field_name in field_names:
            if field_name in discriminator_sequences:
                return discriminator_sequences[field_name]
        return None

    @staticmethod
    def _masked_sequence_l2_error(prediction, target, padding_mask=None, valid_mask=None):
        difference = prediction - target
        if difference.dim() < 3:
            raise ValueError(
                f"Expected sequence tensors with shape (B, T, ...), got {tuple(difference.shape)}"
            )

        reduce_dims = tuple(range(2, difference.dim()))
        token_error = torch.linalg.vector_norm(difference, dim=reduce_dims)
        token_mask = torch.ones_like(token_error)

        if padding_mask is not None:
            token_mask = token_mask * (~padding_mask.bool()).float()

        if valid_mask is not None:
            valid = valid_mask
            if valid.dim() > 2:
                valid = valid.bool().flatten(start_dim=2).all(dim=-1)
            token_mask = token_mask * valid.float()

        return (token_error * token_mask).sum(dim=1) / token_mask.sum(dim=1).clamp_min(1.0)

    def _ensure_discriminator(self, discriminator_sequences):
        if not self.use_discriminator or discriminator_sequences is None:
            return
        if self.discriminator is None:
            motion_dim = discriminator_sequences["generated_motion"].shape[-1]
            style_label_count = discriminator_sequences.get("style_label_count")
            if style_label_count is not None:
                num_style_labels = int(style_label_count.max().item())
            elif "style_label" in discriminator_sequences:
                num_style_labels = int(discriminator_sequences["style_label"].max().item()) + 1
            else:
                raise ValueError(
                    "Conditional discriminator requires filename-derived style_label observations"
                )
            if num_style_labels < 2:
                raise ValueError(
                    "Conditional discriminator mismatch training requires at least two "
                    "filename-derived style labels"
                )
            self.discriminator = MotionStyleDiscriminator(
                motion_dim=motion_dim,
                num_style_labels=num_style_labels,
                hidden_dim=self.discriminator_hidden_dim,
                num_heads=self.discriminator_num_heads,
                num_layers=self.discriminator_num_layers,
                max_sequence_length=self.discriminator_max_sequence_length,
            ).to(self.device)
            self.discriminator_optimizer = optim.Adam(
                self.discriminator.parameters(),
                lr=self.discriminator_learning_rate,
                betas=(0.9, 0.99),
                weight_decay=1e-4,
            )
        if self.multi_gpu and not self._discriminator_synced:
            discriminator_params = [self.discriminator.state_dict()]
            dist.broadcast_object_list(discriminator_params, 0)
            self.discriminator.load_state_dict(discriminator_params[0])
            update_state = torch.tensor(
                [int(self._discriminator_has_been_updated)],
                dtype=torch.long,
                device=self.device,
            )
            dist.broadcast(update_state, 0)
            self._discriminator_has_been_updated = bool(update_state.item())
            self._discriminator_synced = True

    def load_discriminator_state_dict(self, discriminator_state_dict, discriminator_optimizer_state_dict=None):
        if "condition_proj.weight" in discriminator_state_dict:
            raise ValueError(
                "This checkpoint contains the former continuous-condition discriminator. "
                "Restart stage2 from a stage1 checkpoint to train the discrete-label discriminator."
            )
        motion_dim = discriminator_state_dict["motion_proj.weight"].shape[1]
        max_sequence_length = discriminator_state_dict["pos_embedding"].shape[1] - 1
        legacy_state = "head.3.weight" in discriminator_state_dict
        style_head_key = (
            "head.3.weight" if legacy_state else "style_head.2.weight"
        )
        num_style_labels = discriminator_state_dict[style_head_key].shape[0]
        if num_style_labels < 2:
            raise ValueError(
                "This checkpoint contains the old single-head discriminator. "
                "Restart stage2 from a stage1 checkpoint to train the conditional discriminator."
            )
        self.discriminator = MotionStyleDiscriminator(
            motion_dim=motion_dim,
            num_style_labels=num_style_labels,
            hidden_dim=self.discriminator_hidden_dim,
            num_heads=self.discriminator_num_heads,
            num_layers=self.discriminator_num_layers,
            max_sequence_length=max_sequence_length,
        ).to(self.device)
        if legacy_state:
            translated_state = {
                key: value
                for key, value in discriminator_state_dict.items()
                if not key.startswith("head.")
            }
            translated_state.update({
                "output_norm.weight": discriminator_state_dict["head.0.weight"],
                "output_norm.bias": discriminator_state_dict["head.0.bias"],
                "style_head.0.weight": discriminator_state_dict["head.1.weight"],
                "style_head.0.bias": discriminator_state_dict["head.1.bias"],
                "style_head.2.weight": discriminator_state_dict["head.3.weight"],
                "style_head.2.bias": discriminator_state_dict["head.3.bias"],
            })
            self.discriminator.load_state_dict(translated_state, strict=False)
            print(
                "[PPO] Loaded the legacy conditional D encoder/style head; "
                "the new realism head starts from a fresh initialization."
            )
        else:
            self.discriminator.load_state_dict(discriminator_state_dict)
        self._discriminator_has_been_updated = True
        self._discriminator_synced = False
        self.discriminator_optimizer = optim.Adam(
            self.discriminator.parameters(),
            lr=self.discriminator_learning_rate,
            betas=(0.9, 0.99),
            weight_decay=1e-4,
        )
        if discriminator_optimizer_state_dict is not None and not legacy_state:
            self.discriminator_optimizer.load_state_dict(discriminator_optimizer_state_dict)

    def _ensure_real_only_style_classifier(self, discriminator_sequences):
        if (
            not self.use_real_only_style_classifier
            or discriminator_sequences is None
        ):
            return
        if self.real_only_style_classifier is None:
            motion_dim = discriminator_sequences["style_motion"].shape[-1]
            style_label_count = discriminator_sequences.get("style_label_count")
            if style_label_count is not None:
                num_style_labels = int(style_label_count.max().item())
            else:
                style_labels = self._get_sequence_style_labels(
                    discriminator_sequences
                )
                num_style_labels = int(style_labels.max().item()) + 1
            if num_style_labels < 2:
                raise ValueError(
                    "Real-only style classification requires at least two labels"
                )
            self.real_only_style_classifier = MotionStyleDiscriminator(
                motion_dim=motion_dim,
                num_style_labels=num_style_labels,
                hidden_dim=self.discriminator_hidden_dim,
                num_heads=self.discriminator_num_heads,
                num_layers=self.discriminator_num_layers,
                max_sequence_length=self.discriminator_max_sequence_length,
            ).to(self.device)
            self.real_only_style_classifier_optimizer = optim.Adam(
                self.real_only_style_classifier.parameters(),
                lr=self.real_only_style_classifier_learning_rate,
                betas=(0.9, 0.99),
                weight_decay=1e-4,
            )
        if self.multi_gpu and not self._real_only_style_classifier_synced:
            classifier_state = [
                self.real_only_style_classifier.state_dict()
            ]
            dist.broadcast_object_list(classifier_state, 0)
            self.real_only_style_classifier.load_state_dict(
                classifier_state[0]
            )
            updated_state = torch.tensor(
                [int(self._real_only_style_classifier_has_been_updated)],
                dtype=torch.long,
                device=self.device,
            )
            dist.broadcast(updated_state, 0)
            self._real_only_style_classifier_has_been_updated = bool(
                updated_state.item()
            )
            self._real_only_style_classifier_synced = True

    def load_real_only_style_classifier_state_dict(
        self,
        classifier_state_dict,
        optimizer_state_dict=None,
    ):
        motion_dim = classifier_state_dict["motion_proj.weight"].shape[1]
        max_sequence_length = (
            classifier_state_dict["pos_embedding"].shape[1] - 1
        )
        legacy_state = "head.3.weight" in classifier_state_dict
        style_head_key = (
            "head.3.weight" if legacy_state else "style_head.2.weight"
        )
        num_style_labels = classifier_state_dict[style_head_key].shape[0]
        self.real_only_style_classifier = MotionStyleDiscriminator(
            motion_dim=motion_dim,
            num_style_labels=num_style_labels,
            hidden_dim=self.discriminator_hidden_dim,
            num_heads=self.discriminator_num_heads,
            num_layers=self.discriminator_num_layers,
            max_sequence_length=max_sequence_length,
        ).to(self.device)
        if legacy_state:
            translated_state = {
                key: value
                for key, value in classifier_state_dict.items()
                if not key.startswith("head.")
            }
            translated_state.update({
                "output_norm.weight": classifier_state_dict["head.0.weight"],
                "output_norm.bias": classifier_state_dict["head.0.bias"],
                "style_head.0.weight": classifier_state_dict["head.1.weight"],
                "style_head.0.bias": classifier_state_dict["head.1.bias"],
                "style_head.2.weight": classifier_state_dict["head.3.weight"],
                "style_head.2.bias": classifier_state_dict["head.3.bias"],
            })
            self.real_only_style_classifier.load_state_dict(
                translated_state, strict=False
            )
        else:
            self.real_only_style_classifier.load_state_dict(classifier_state_dict)
        self.real_only_style_classifier_optimizer = optim.Adam(
            self.real_only_style_classifier.parameters(),
            lr=self.real_only_style_classifier_learning_rate,
            betas=(0.9, 0.99),
            weight_decay=1e-4,
        )
        if optimizer_state_dict is not None and not legacy_state:
            self.real_only_style_classifier_optimizer.load_state_dict(
                optimizer_state_dict
            )
        self._real_only_style_classifier_has_been_updated = True
        self._real_only_style_classifier_synced = False

    @staticmethod
    def _get_style_label_count(observations, style_labels):
        style_label_count = observations.get("style_label_count")
        if style_label_count is not None:
            return int(style_label_count.max().item())
        return int(style_labels.max().item()) + 1

    def _ensure_latent_discriminator(self, generated_latent, style_labels, style_label_count=None):
        if not self.use_latent_discriminator:
            return
        if self.latent_discriminator is None:
            num_style_labels = (
                int(style_label_count)
                if style_label_count is not None
                else int(style_labels.max().item()) + 1
            )
            if num_style_labels < 2:
                raise ValueError("Latent discriminator requires at least two style labels")
            self.latent_discriminator = LatentStyleDiscriminator(
                latent_dim=generated_latent.shape[-1],
                num_style_labels=num_style_labels,
                hidden_dim=self.latent_discriminator_hidden_dim,
            ).to(self.device)
            self.latent_discriminator_optimizer = optim.Adam(
                self.latent_discriminator.parameters(),
                lr=self.latent_discriminator_learning_rate,
                betas=(0.9, 0.99),
                weight_decay=1e-4,
            )
        if self.multi_gpu and not self._latent_discriminator_synced:
            latent_discriminator_params = [self.latent_discriminator.state_dict()]
            dist.broadcast_object_list(latent_discriminator_params, 0)
            self.latent_discriminator.load_state_dict(latent_discriminator_params[0])
            self._latent_discriminator_synced = True

    def load_latent_discriminator_state_dict(
        self,
        latent_discriminator_state_dict,
        latent_discriminator_optimizer_state_dict=None,
    ):
        latent_dim = latent_discriminator_state_dict["input_norm.weight"].shape[0]
        num_style_labels = latent_discriminator_state_dict["head.weight"].shape[0]
        hidden_dim = latent_discriminator_state_dict["backbone.0.weight"].shape[0]
        self.latent_discriminator = LatentStyleDiscriminator(
            latent_dim=latent_dim,
            num_style_labels=num_style_labels,
            hidden_dim=hidden_dim,
        ).to(self.device)
        self.latent_discriminator.load_state_dict(latent_discriminator_state_dict)
        self._latent_discriminator_synced = False
        self.latent_discriminator_optimizer = optim.Adam(
            self.latent_discriminator.parameters(),
            lr=self.latent_discriminator_learning_rate,
            betas=(0.9, 0.99),
            weight_decay=1e-4,
        )
        if latent_discriminator_optimizer_state_dict is not None:
            self.latent_discriminator_optimizer.load_state_dict(
                latent_discriminator_optimizer_state_dict
            )

    def _latent_adversarial_coef(self, current_learning_iteration):
        if self._latent_stage2_start_iteration is None:
            self._latent_stage2_start_iteration = int(current_learning_iteration)
        relative_iteration = self._latent_stage2_iteration
        if relative_iteration < self.latent_discriminator_warmup_steps:
            return 0.0, relative_iteration
        if self.latent_aux_adversarial_ramp_steps == 0:
            return self.latent_aux_adversarial_coef, relative_iteration
        ramp_iteration = relative_iteration - self.latent_discriminator_warmup_steps
        ramp_fraction = min(
            max(ramp_iteration / self.latent_aux_adversarial_ramp_steps, 0.0), 1.0
        )
        return self.latent_aux_adversarial_coef * ramp_fraction, relative_iteration

    def _motion_discriminator_reward_coef(
        self,
        current_learning_iteration,
        real_accuracy,
        style_validation_accuracy,
        style_validation_margin,
    ):
        if self._discriminator_training_start_iteration is None:
            self._discriminator_training_start_iteration = int(
                current_learning_iteration
            )
        training_iteration = max(
            int(current_learning_iteration)
            - int(self._discriminator_training_start_iteration),
            0,
        )
        warmup_complete = (
            training_iteration >= self.discriminator_reward_warmup_steps
        )
        accuracy_ready = (
            real_accuracy
            >= self.discriminator_reward_min_real_accuracy
            and style_validation_accuracy
            >= self.discriminator_reward_min_style_accuracy
            and style_validation_margin
            >= self.discriminator_reward_min_style_margin
        )
        if not warmup_complete or not accuracy_ready:
            return 0.0, training_iteration, 0, 0.0, False
        if self._discriminator_reward_start_iteration is None:
            self._discriminator_reward_start_iteration = int(
                current_learning_iteration
            )
        relative_iteration = max(
            int(current_learning_iteration)
            - int(self._discriminator_reward_start_iteration),
            0,
        )
        if self.discriminator_reward_ramp_steps == 0:
            return (
                self.discriminator_reward_coef,
                training_iteration,
                relative_iteration,
                1.0,
                True,
            )
        ramp_fraction = min(
            relative_iteration / self.discriminator_reward_ramp_steps,
            1.0,
        )
        effective_coef = self.discriminator_reward_start_coef + ramp_fraction * (
            self.discriminator_reward_coef
            - self.discriminator_reward_start_coef
        )
        return (
            effective_coef,
            training_iteration,
            relative_iteration,
            ramp_fraction,
            True,
        )

    @staticmethod
    def _globally_balanced_discriminator_loss(
        real_target_loss,
        real_wrong_loss,
        fake_target_loss,
        fake_wrong_loss,
    ):
        """Balance the sole positive group against all three negatives."""
        negative_loss = (
            real_wrong_loss + fake_target_loss + fake_wrong_loss
        ) / 3.0
        return real_target_loss + negative_loss, negative_loss

    @staticmethod
    def _blend_average_and_hard_wrong_loss(
        average_wrong_loss,
        hard_wrong_loss,
        hard_wrong_coef,
    ):
        """Mix mean- and hardest-wrong BCE without changing group scale."""
        if hard_wrong_coef == 0.0:
            return average_wrong_loss
        return (
            average_wrong_loss + hard_wrong_coef * hard_wrong_loss
        ) / (1.0 + hard_wrong_coef)

    def _sync_latent_schedule_state(self):
        if not self.multi_gpu:
            return
        start_iteration = (
            -1
            if self._latent_stage2_start_iteration is None
            else self._latent_stage2_start_iteration
        )
        schedule_state = torch.tensor(
            [self._latent_stage2_iteration, start_iteration],
            dtype=torch.long,
            device=self.device,
        )
        dist.broadcast(schedule_state, 0)
        self._latent_stage2_iteration = int(schedule_state[0].item())
        self._latent_stage2_start_iteration = (
            None if schedule_state[1].item() < 0 else int(schedule_state[1].item())
        )

    @staticmethod
    def _group_balanced_head_bce_per_sample(
        all_logits, style_labels, target_value
    ):
        """Return equally weighted target/wrong-head BCE for each sample."""
        target_mask = F.one_hot(
            style_labels,
            num_classes=all_logits.shape[1],
        ).bool()
        target_logits = all_logits.gather(1, style_labels.unsqueeze(1)).squeeze(1)
        target_loss = F.binary_cross_entropy_with_logits(
            target_logits,
            torch.full_like(target_logits, target_value),
            reduction="none",
        )
        if all_logits.shape[1] <= 1:
            wrong_loss = torch.zeros_like(target_loss)
        else:
            wrong_logits = all_logits[~target_mask].view(
                all_logits.shape[0], all_logits.shape[1] - 1
            )
            wrong_loss = F.binary_cross_entropy_with_logits(
                wrong_logits,
                torch.zeros_like(wrong_logits),
                reduction="none",
            ).mean(dim=1)
        return target_loss + wrong_loss, target_loss, wrong_loss, target_mask

    @staticmethod
    def _group_balanced_head_bce(all_logits, style_labels, target_value):
        """Give the target head and the set of wrong heads equal loss weight."""
        _, target, wrong, target_mask = (
            PPO._group_balanced_head_bce_per_sample(
                all_logits, style_labels, target_value
            )
        )
        target_loss = target.mean()
        wrong_loss = wrong.mean()
        return target_loss + wrong_loss, target_loss, wrong_loss, target_mask

    @staticmethod
    def _standardize_latent_discriminator_inputs(
        generated_latent, real_latent, eps=1e-5
    ):
        """Unit-normalize residuals, then share one latent-D center/scale."""
        if generated_latent.shape != real_latent.shape:
            raise ValueError(
                "Generated and real latent tensors must have matching shapes"
            )
        raw_generated_latent = generated_latent
        raw_real_latent = real_latent
        generated_latent = F.normalize(generated_latent, dim=-1, eps=eps)
        real_latent = F.normalize(real_latent, dim=-1, eps=eps)
        with torch.no_grad():
            joint_latent = torch.cat(
                (generated_latent.detach(), real_latent.detach()), dim=0
            )
            joint_center = joint_latent.mean(dim=0)
            joint_scale = joint_latent.var(dim=0, unbiased=False).add(eps).sqrt()
            joint_scale = joint_scale.clamp_min(eps)

        generated_input = (generated_latent - joint_center) / joint_scale
        real_input = (real_latent - joint_center) / joint_scale

        def channel_mean(feature):
            return feature.detach().mean(dim=0)

        def channel_rms(feature):
            return feature.detach().pow(2).mean().sqrt()

        stats = {
            "D_input_raw_mean_gap_rms": (
                channel_mean(raw_generated_latent)
                - channel_mean(raw_real_latent)
            ).pow(2).mean().sqrt(),
            "D_input_raw_generated_rms": channel_rms(raw_generated_latent),
            "D_input_raw_real_rms": channel_rms(raw_real_latent),
            "D_input_normalized_generated_norm": generated_latent.detach()
            .norm(dim=-1)
            .mean(),
            "D_input_normalized_real_norm": real_latent.detach()
            .norm(dim=-1)
            .mean(),
            "D_input_standardized_mean_gap_rms": (
                channel_mean(generated_input) - channel_mean(real_input)
            ).pow(2).mean().sqrt(),
            "D_input_standardized_generated_rms": channel_rms(generated_input),
            "D_input_standardized_real_rms": channel_rms(real_input),
            "D_input_shared_scale_p50": torch.quantile(joint_scale, 0.5),
            "D_input_shared_scale_p99": torch.quantile(joint_scale, 0.99),
        }
        return generated_input, real_input, stats

    def _update_latent_discriminator(self, generated_latent, real_latent, style_labels):
        real_all_logits = self.latent_discriminator.forward_all_logits(real_latent.detach())
        fake_all_logits = self.latent_discriminator.forward_all_logits(
            generated_latent.detach()
        )
        real_targets = F.one_hot(
            style_labels,
            num_classes=self.latent_discriminator.num_style_labels,
        ).to(dtype=real_all_logits.dtype)
        fake_targets = torch.zeros_like(fake_all_logits)

        legacy_loss_real = F.binary_cross_entropy_with_logits(
            real_all_logits,
            real_targets,
        )
        legacy_loss_fake = F.binary_cross_entropy_with_logits(
            fake_all_logits,
            fake_targets,
        )
        loss_real, loss_real_target, loss_real_wrong, target_mask = (
            self._group_balanced_head_bce(
                real_all_logits,
                style_labels,
                target_value=1.0,
            )
        )
        loss_fake, loss_fake_target, loss_fake_wrong, _ = (
            self._group_balanced_head_bce(
                fake_all_logits,
                style_labels,
                target_value=0.0,
            )
        )
        discriminator_loss, negative_loss = (
            self._globally_balanced_discriminator_loss(
                loss_real_target,
                loss_real_wrong,
                loss_fake_target,
                loss_fake_wrong,
            )
        )

        wrong_head_mask = ~target_mask
        real_logits = real_all_logits.gather(1, style_labels.unsqueeze(1)).squeeze(1)
        wrong_real_logits = real_all_logits[wrong_head_mask]
        max_wrong_real_logits = real_all_logits.masked_fill(
            target_mask, -torch.inf
        ).max(dim=1).values

        if torch.isfinite(discriminator_loss):
            self.latent_discriminator_optimizer.zero_grad()
            discriminator_loss.backward()
            self._all_reduce_module_grads(self.latent_discriminator)
            nn.utils.clip_grad_norm_(self.latent_discriminator.parameters(), self.max_grad_norm)
            self.latent_discriminator_optimizer.step()
            self.latent_discriminator_optimizer.zero_grad(set_to_none=True)

        return {
            "D_loss": discriminator_loss.detach(),
            "D_real_group_balanced_bce": loss_real.detach(),
            "D_real_target_bce": loss_real_target.detach(),
            "D_real_wrong_bce": loss_real_wrong.detach(),
            "D_fake_group_balanced_bce": loss_fake.detach(),
            "D_fake_target_bce": loss_fake_target.detach(),
            "D_fake_wrong_bce": loss_fake_wrong.detach(),
            "D_negative_balanced_bce": negative_loss.detach(),
            "D_real_all_head_bce": legacy_loss_real.detach(),
            "D_fake_all_head_bce": legacy_loss_fake.detach(),
            "D_real_target_logit": real_logits.detach().mean(),
            "D_real_max_wrong_head_logit": max_wrong_real_logits.detach().mean(),
            "D_fake_all_head_logit": fake_all_logits.detach().mean(),
            "D_real_target_accuracy": (real_logits.detach() > 0).float().mean(),
            "D_real_wrong_accuracy": (wrong_real_logits.detach() < 0).float().mean(),
            "D_real_conditional_accuracy": (
                (real_logits.detach() > 0)
                & (max_wrong_real_logits.detach() < 0)
            ).float().mean(),
            "D_fake_all_head_accuracy": (
                fake_all_logits.detach() < 0
            ).float().mean(),
        }

    def _compute_latent_actor_losses(self, generated_latent, style_labels):
        parameter_states = [
            parameter.requires_grad for parameter in self.latent_discriminator.parameters()
        ]
        for parameter in self.latent_discriminator.parameters():
            parameter.requires_grad_(False)
        try:
            all_logits = self.latent_discriminator.forward_all_logits(generated_latent)
            targets = F.one_hot(
                style_labels,
                num_classes=self.latent_discriminator.num_style_labels,
            ).to(dtype=all_logits.dtype)
            legacy_adversarial_loss = F.binary_cross_entropy_with_logits(
                all_logits,
                targets,
            )
            (
                adversarial_loss,
                target_adversarial_loss,
                wrong_adversarial_loss,
                _,
            ) = self._group_balanced_head_bce(
                all_logits,
                style_labels,
                target_value=1.0,
            )
            target_logits = all_logits.gather(1, style_labels.unsqueeze(1)).squeeze(1)
            max_wrong_logits = all_logits.masked_fill(
                targets.bool(), -torch.inf
            ).max(dim=1).values
        finally:
            for parameter, requires_grad in zip(
                self.latent_discriminator.parameters(), parameter_states
            ):
                parameter.requires_grad_(requires_grad)
        return adversarial_loss, {
            "G_group_balanced_bce": adversarial_loss.detach(),
            "G_target_bce": target_adversarial_loss.detach(),
            "G_wrong_bce": wrong_adversarial_loss.detach(),
            "G_all_head_bce": legacy_adversarial_loss.detach(),
            "G_target_head_logit": target_logits.detach().mean(),
            "G_max_wrong_head_logit": max_wrong_logits.detach().mean(),
            "G_target_wrong_margin": (
                target_logits.detach() - max_wrong_logits.detach()
            ).mean(),
            "G_conditional_accuracy": (
                (target_logits.detach() > 0)
                & (max_wrong_logits.detach() < 0)
            ).float().mean(),
            "G_head_selection_accuracy": (
                target_logits.detach() > max_wrong_logits.detach()
            ).float().mean(),
        }

    def _get_style_actor_parameters(self):
        if not hasattr(self.actor_critic, "_get_optimizer_group_name"):
            return []
        return [
            parameter
            for name, parameter in self.actor_critic.named_parameters()
            if parameter.requires_grad
            and name.startswith("actor_stream_modules.")
            and self.actor_critic._get_optimizer_group_name(name) == "style"
        ]

    def _compute_style_gradient_stats(self, objectives):
        parameters = self._get_style_actor_parameters()
        if not parameters:
            return {}

        stats = {"parameter_count": float(sum(p.numel() for p in parameters))}
        reference_grads = None
        total_grads = [None] * len(parameters)
        for name, (objective, coefficient) in objectives.items():
            if coefficient == 0.0 or not objective.requires_grad:
                continue
            grads = torch.autograd.grad(
                objective,
                parameters,
                retain_graph=True,
                allow_unused=True,
            )
            norm_sq = objective.new_zeros((), dtype=torch.float32)
            for grad in grads:
                if grad is not None:
                    norm_sq = norm_sq + grad.detach().float().pow(2).sum()
            grad_norm = norm_sq.sqrt()
            stats[f"{name}_raw"] = float(grad_norm.item())
            stats[f"{name}_weighted"] = float(abs(coefficient) * grad_norm.item())

            if name == "ppo_surrogate":
                reference_grads = [
                    None if grad is None else grad.detach()
                    for grad in grads
                ]
            elif reference_grads is not None:
                dot = objective.new_zeros((), dtype=torch.float32)
                reference_norm_sq = objective.new_zeros((), dtype=torch.float32)
                for reference_grad, grad in zip(reference_grads, grads):
                    if reference_grad is None or grad is None:
                        continue
                    dot = dot + (reference_grad.float() * grad.detach().float()).sum()
                    reference_norm_sq = reference_norm_sq + reference_grad.float().pow(2).sum()
                denominator = reference_norm_sq.sqrt() * grad_norm
                stats[f"{name}_cosine_to_ppo"] = float(
                    (dot / denominator.clamp_min(1e-12)).item()
                )

            if coefficient != 0.0:
                for index, grad in enumerate(grads):
                    if grad is None:
                        continue
                    weighted_grad = grad.detach() * coefficient
                    total_grads[index] = (
                        weighted_grad
                        if total_grads[index] is None
                        else total_grads[index] + weighted_grad
                    )

        total_norm_sq = sum(
            (grad.float().pow(2).sum() for grad in total_grads if grad is not None),
            torch.zeros((), device=self.device),
        )
        stats["total_weighted"] = float(total_norm_sq.sqrt().item())
        return stats

    @staticmethod
    def _adaptive_style_contrastive_coefficient(
        base_coefficient,
        current_coefficient,
        ppo_weighted_gradient_norm,
        contrastive_raw_gradient_norm,
        generated_anchor_accuracy,
        target_wrong_margin,
        target_gradient_ratio,
        accuracy_threshold,
        margin_threshold,
        maximum_coefficient,
        smoothing,
        eps=1e-12,
    ):
        if base_coefficient <= 0.0:
            return 0.0, False
        plateau_active = (
            generated_anchor_accuracy < accuracy_threshold
            or target_wrong_margin < margin_threshold
        )
        if not plateau_active or target_gradient_ratio <= 0.0:
            return float(base_coefficient), plateau_active
        if (
            ppo_weighted_gradient_norm <= eps
            or contrastive_raw_gradient_norm <= eps
        ):
            return float(current_coefficient), plateau_active
        requested = (
            target_gradient_ratio
            * ppo_weighted_gradient_norm
            / contrastive_raw_gradient_norm
        )
        requested = min(
            max(float(base_coefficient), float(requested)),
            float(maximum_coefficient),
        )
        updated = (
            float(smoothing) * float(current_coefficient)
            + (1.0 - float(smoothing)) * requested
        )
        return updated, plateau_active

    def load_motion_contrastive_state(self, checkpoint):
        """Restore only when enabled; old checkpoints start at the configured base."""
        base = self.auxiliary_motion_residual_contrastive_loss_coef
        enabled = base > 0 and self.auxiliary_motion_residual_adaptive_gradient_ratio > 0
        coefficient = checkpoint.get('motion_contrastive_effective_coef', base)
        coefficient = base if coefficient is None else float(coefficient)
        if not torch.isfinite(torch.tensor(coefficient)):
            coefficient = base
        self._effective_motion_contrastive_loss_coef = (
            min(max(base, coefficient), self.auxiliary_motion_residual_adaptive_max_coef)
            if enabled else base
        )
        self._motion_contrastive_plateau_active = (
            bool(checkpoint.get('motion_contrastive_plateau_active', False)) if enabled else False
        )

    def _sync_motion_contrastive_state(self):
        # Also overrides a restored coefficient if configuration disabled adaptation.
        if (self.auxiliary_motion_residual_contrastive_loss_coef <= 0
                or self.auxiliary_motion_residual_adaptive_gradient_ratio <= 0):
            self._effective_motion_contrastive_loss_coef = self.auxiliary_motion_residual_contrastive_loss_coef
            self._motion_contrastive_plateau_active = False
        if self.multi_gpu:
            state = torch.tensor([
                self._effective_motion_contrastive_loss_coef,
                float(self._motion_contrastive_plateau_active),
            ], device=self.device)
            dist.broadcast(state, 0)
            self._effective_motion_contrastive_loss_coef = float(state[0].item())
            self._motion_contrastive_plateau_active = bool(state[1].item())

    def _update_motion_contrastive_coefficient(self, current_coefficient, auxiliary_stats):
        """Same plateau controller as latent contrastive, with independent state.

        Use real-anchor classification when enabled, otherwise pair discrimination.
        Synchronize scalar evidence across ranks before updating the coefficient;
        all loss/gradient logging for this minibatch still uses its old coefficient.
        """
        use_reference = any((
            self.auxiliary_motion_residual_target_attraction_coef,
            self.auxiliary_motion_residual_anchor_margin_coef,
            self.auxiliary_motion_residual_norm_coef,
        ))
        accuracy_key = 'motion_reference_accuracy' if use_reference else 'motion_residual_contrastive_accuracy'
        margin_key = 'motion_reference_target_wrong_margin' if use_reference else 'motion_residual_target_wrong_margin'
        valid_key = 'motion_reference_valid_fraction' if use_reference else 'motion_residual_pair_fraction'
        local_valid = float(auxiliary_stats[valid_key].item())
        evidence = torch.tensor([
            self.last_style_gradient_stats.get('ppo_surrogate_weighted', 0.0),
            self.last_style_gradient_stats.get('motion_residual_contrastive_raw', 0.0),
            float(auxiliary_stats[accuracy_key].item()) * local_valid,
            float(auxiliary_stats[margin_key].item()) * local_valid,
            local_valid,
        ], device=self.device, dtype=torch.float64)
        if self.multi_gpu:
            dist.all_reduce(evidence, op=dist.ReduceOp.SUM)
            evidence /= self.multi_gpu_size
        ppo_norm, motion_norm, accuracy, margin, valid = evidence.tolist()
        next_coefficient, plateau = current_coefficient, self._motion_contrastive_plateau_active
        if valid > 0 and torch.isfinite(evidence).all():
            # A rank without usable anchors must not dilute the other rank's accuracy.
            accuracy, margin = accuracy / valid, margin / valid
            next_coefficient, plateau = self._adaptive_style_contrastive_coefficient(
                self.auxiliary_motion_residual_contrastive_loss_coef,
                current_coefficient, ppo_norm, motion_norm, accuracy, margin,
                self.auxiliary_motion_residual_adaptive_gradient_ratio,
                self.auxiliary_motion_residual_plateau_accuracy_threshold,
                self.auxiliary_motion_residual_plateau_margin_threshold,
                self.auxiliary_motion_residual_adaptive_max_coef,
                self.auxiliary_motion_residual_adaptive_smoothing,
            )
        self._effective_motion_contrastive_loss_coef = next_coefficient
        self._motion_contrastive_plateau_active = plateau
        self._sync_motion_contrastive_state()
        self.last_style_gradient_stats.update({
            'motion_contrastive_effective_coef': current_coefficient,
            'motion_contrastive_next_coef': self._effective_motion_contrastive_loss_coef,
            'motion_contrastive_plateau_active': float(self._motion_contrastive_plateau_active),
            'motion_contrastive_achieved_gradient_ratio': current_coefficient * motion_norm / max(ppo_norm, 1e-12),
            'motion_contrastive_target_gradient_ratio': self.auxiliary_motion_residual_adaptive_gradient_ratio,
        })

    def _select_valid_discriminator_sequences(self, discriminator_sequences):
        if "padding_mask" not in discriminator_sequences and "valid_mask" not in discriminator_sequences:
            return {key: value for key, value in discriminator_sequences.items() if key not in ("padding_mask", "valid_mask")}
        valid = self._get_discriminator_sequence_validity(discriminator_sequences)
        if not valid.any():
            return None
        return {
            key: value[valid] if isinstance(value, torch.Tensor) and value.shape[0] == valid.shape[0] else value
            for key, value in discriminator_sequences.items()
            if key not in ("padding_mask", "valid_mask")
        }

    @staticmethod
    def _get_discriminator_sequence_validity(discriminator_sequences):
        num_sequences = discriminator_sequences["generated_motion"].shape[0]
        device = discriminator_sequences["generated_motion"].device
        valid = torch.ones(num_sequences, dtype=torch.bool, device=device)
        padding_mask = discriminator_sequences.get("padding_mask", None)
        if padding_mask is not None:
            valid &= ~padding_mask.bool().any(dim=1)
        valid_mask = discriminator_sequences.get("valid_mask", None)
        if valid_mask is not None:
            token_valid = valid_mask.bool()
            if token_valid.dim() > 2:
                token_valid = token_valid.flatten(start_dim=2).all(dim=-1)
            valid &= token_valid.all(dim=1)
        style_labels = discriminator_sequences.get("style_label")
        if style_labels is not None:
            labels = style_labels.long()
            if labels.dim() > 1:
                labels = labels.flatten(start_dim=1)
                valid &= (labels >= 0).all(dim=1)
                valid &= (labels == labels[:, :1]).all(dim=1)
            else:
                valid &= labels >= 0
        return valid

    @staticmethod
    def _get_sequence_style_labels(discriminator_sequences):
        style_labels = discriminator_sequences.get("style_label")
        if style_labels is None:
            raise ValueError("Discriminator sequence is missing style_label")
        labels = style_labels.long()
        if labels.dim() > 1:
            labels = labels.flatten(start_dim=1)
            if not (labels == labels[:, :1]).all():
                raise ValueError("A discriminator sequence contains multiple style labels")
            labels = labels[:, 0]
        return labels.reshape(-1)

    @staticmethod
    def _get_sequence_style_clip_indices(discriminator_sequences):
        clip_indices = discriminator_sequences.get("style_clip_index")
        if clip_indices is None:
            raise ValueError(
                "Real-only style classification requires style_clip_index"
            )
        clip_indices = clip_indices.long()
        if clip_indices.dim() > 1:
            clip_indices = clip_indices.flatten(start_dim=1)
            if not (clip_indices == clip_indices[:, :1]).all():
                raise ValueError(
                    "A discriminator sequence contains multiple style clips"
                )
            clip_indices = clip_indices[:, 0]
        return clip_indices.reshape(-1)

    @staticmethod
    def _real_only_style_validation_mask(clip_indices, modulus):
        # The split is stable across iterations and ranks.  Every temporal
        # window from one clip stays on one side of the split, preventing the
        # severe leakage caused by randomly splitting overlapping windows.
        clip_indices = clip_indices.long().reshape(-1)
        hashed = (
            clip_indices * 1103515245 + 12345
        ).remainder(2147483647)
        return hashed.remainder(int(modulus)) == 0

    def _style_head_ranking_stats(
        self,
        all_logits,
        style_labels,
        prefix,
        include_per_label=True,
    ):
        """Return rank-based conditional metrics, aggregated across ranks."""
        with torch.no_grad():
            logits = all_logits.detach()
            labels = style_labels.long().reshape(-1)
            num_labels = logits.shape[1]
            target_mask = F.one_hot(
                labels, num_classes=num_labels
            ).bool()
            target_logits = logits.gather(
                1, labels.unsqueeze(1)
            ).squeeze(1)
            max_wrong_logits = logits.masked_fill(
                target_mask, -torch.inf
            ).max(dim=1).values
            margins = target_logits - max_wrong_logits
            correct = (margins > 0.0).to(logits.dtype)

            counts = torch.bincount(
                labels, minlength=num_labels
            ).to(logits.dtype)
            correct_sums = logits.new_zeros(num_labels)
            margin_sums = logits.new_zeros(num_labels)
            target_sums = logits.new_zeros(num_labels)
            wrong_sums = logits.new_zeros(num_labels)
            correct_sums.index_add_(0, labels, correct)
            margin_sums.index_add_(0, labels, margins)
            target_sums.index_add_(0, labels, target_logits)
            wrong_sums.index_add_(0, labels, max_wrong_logits)
            aggregates = torch.stack((
                counts,
                correct_sums,
                margin_sums,
                target_sums,
                wrong_sums,
            ))
            if self.multi_gpu:
                dist.all_reduce(aggregates, op=dist.ReduceOp.SUM)

            global_count = aggregates[0].sum().clamp_min(1.0)
            margin_p10 = torch.quantile(margins, 0.1)
            if self.multi_gpu:
                dist.all_reduce(margin_p10, op=dist.ReduceOp.SUM)
                margin_p10 /= self.multi_gpu_size
            stats = {
                f"{prefix}head_selection_accuracy": (
                    aggregates[1].sum() / global_count
                ).item(),
                f"{prefix}target_wrong_margin": (
                    aggregates[2].sum() / global_count
                ).item(),
                f"{prefix}target_wrong_margin_p10": margin_p10.item(),
            }
            if include_per_label:
                for label in range(num_labels):
                    count = aggregates[0, label]
                    denominator = count.clamp_min(1.0)
                    metric_prefix = (
                        f"{prefix}per_label/style_{label}/"
                    )
                    stats.update({
                        f"{metric_prefix}count": count.item(),
                        f"{metric_prefix}head_selection_accuracy": (
                            aggregates[1, label] / denominator
                        ).item(),
                        f"{metric_prefix}target_wrong_margin": (
                            aggregates[2, label] / denominator
                        ).item(),
                        f"{metric_prefix}target_logit": (
                            aggregates[3, label] / denominator
                        ).item(),
                        f"{metric_prefix}max_wrong_logit": (
                            aggregates[4, label] / denominator
                        ).item(),
                    })
            return stats

    def _all_reduce_module_grads(self, module):
        if not self.multi_gpu or module is None:
            return
        all_grads_list = []
        for param in module.parameters():
            if param.grad is not None:
                all_grads_list.append(param.grad.view(-1))
        if len(all_grads_list) == 0:
            return
        all_grads = torch.cat(all_grads_list)
        dist.all_reduce(all_grads, op=dist.ReduceOp.SUM)
        offset = 0
        for param in module.parameters():
            if param.grad is not None:
                param.grad.data.copy_(
                    all_grads[offset : offset + param.numel()].view_as(param.grad.data) / self.multi_gpu_size
                )
                offset += param.numel()

    def _update_real_only_style_classifier(self, current_learning_iteration):
        if not self.use_real_only_style_classifier or self.storage is None:
            return
        discriminator_sequences = self.storage.get_discriminator_sequences(
            self.discriminator_sequence_length
        )
        if discriminator_sequences is None:
            return
        sequence_valid = self._get_discriminator_sequence_validity(
            discriminator_sequences
        )
        discriminator_sequences = self._select_valid_discriminator_sequences(
            discriminator_sequences
        )
        if discriminator_sequences is None:
            self.last_real_only_style_classifier_stats = {
                "valid_sequence_fraction": sequence_valid.float().mean().item(),
                "updated": 0.0,
            }
            return
        self._ensure_real_only_style_classifier(discriminator_sequences)
        if (
            self._real_only_style_classifier_has_been_updated
            and current_learning_iteration
            % self.real_only_style_classifier_update_interval
            != 0
        ):
            self.last_real_only_style_classifier_stats = {
                **self.last_real_only_style_classifier_stats,
                "valid_sequence_fraction": sequence_valid.float().mean().item(),
                "updated": 0.0,
            }
            return

        style_motion = discriminator_sequences["style_motion"].detach()
        style_labels = self._get_sequence_style_labels(
            discriminator_sequences
        )
        clip_indices = self._get_sequence_style_clip_indices(
            discriminator_sequences
        )
        validation_mask = self._real_only_style_validation_mask(
            clip_indices,
            self.real_only_style_classifier_validation_modulus,
        )
        training_mask = ~validation_mask
        if not training_mask.any() or not validation_mask.any():
            self.last_real_only_style_classifier_stats = {
                "valid_sequence_fraction": sequence_valid.float().mean().item(),
                "training_fraction": training_mask.float().mean().item(),
                "validation_fraction": validation_mask.float().mean().item(),
                "updated": 0.0,
            }
            return

        self.real_only_style_classifier.train()
        train_all_logits = (
            self.real_only_style_classifier.forward_all_logits(style_motion)
        )
        train_loss = F.cross_entropy(
            train_all_logits[training_mask],
            style_labels[training_mask],
        )
        if not torch.isfinite(train_loss):
            self.last_real_only_style_classifier_stats = {
                "valid_sequence_fraction": sequence_valid.float().mean().item(),
                "updated": 0.0,
                "nonfinite_loss": 1.0,
            }
            return
        self.real_only_style_classifier_optimizer.zero_grad()
        train_loss.backward()
        self._all_reduce_module_grads(self.real_only_style_classifier)
        gradient_norm = nn.utils.clip_grad_norm_(
            self.real_only_style_classifier.parameters(), self.max_grad_norm
        )
        self.real_only_style_classifier_optimizer.step()
        self._real_only_style_classifier_has_been_updated = True

        self.real_only_style_classifier.eval()
        with torch.no_grad():
            evaluation_logits = (
                self.real_only_style_classifier.forward_all_logits(
                    style_motion
                )
            )
            post_update_train_loss = F.cross_entropy(
                evaluation_logits[training_mask],
                style_labels[training_mask],
            )
            validation_loss = F.cross_entropy(
                evaluation_logits[validation_mask],
                style_labels[validation_mask],
            )
        training_stats = self._style_head_ranking_stats(
            evaluation_logits[training_mask],
            style_labels[training_mask],
            "train_",
            include_per_label=True,
        )
        validation_stats = self._style_head_ranking_stats(
            evaluation_logits[validation_mask],
            style_labels[validation_mask],
            "validation_",
            include_per_label=True,
        )
        self.last_real_only_style_classifier_stats = {
            "valid_sequence_fraction": sequence_valid.float().mean().item(),
            "training_fraction": training_mask.float().mean().item(),
            "validation_fraction": validation_mask.float().mean().item(),
            "training_clip_count": float(
                torch.unique(clip_indices[training_mask]).numel()
            ),
            "validation_clip_count": float(
                torch.unique(clip_indices[validation_mask]).numel()
            ),
            "train_loss": post_update_train_loss.item(),
            "validation_loss": validation_loss.item(),
            "gradient_norm": float(gradient_norm.item()),
            "updated": 1.0,
            **training_stats,
            **validation_stats,
        }
        self.real_only_style_classifier.train()

    def _update_discriminator(self, current_learning_iteration):
        if not self.use_discriminator or self.storage is None:
            return
        discriminator_sequences = self.storage.get_discriminator_sequences(
            self.discriminator_sequence_length
        )
        if discriminator_sequences is None:
            return
        self._ensure_discriminator(discriminator_sequences)
        sequence_valid = self._get_discriminator_sequence_validity(
            discriminator_sequences
        )
        validity_stats = {
            "valid_sequence_fraction": sequence_valid.float().mean().item(),
            "num_valid_sequences": float(sequence_valid.sum().item()),
        }
        realism_update_due = (
            not self._discriminator_has_been_updated
            or current_learning_iteration % self.discriminator_update_interval == 0
        )
        style_update_due = (
            not self._discriminator_has_been_updated
            or current_learning_iteration
            % self.discriminator_style_update_interval
            == 0
        )
        if not realism_update_due and not style_update_due:
            self.last_discriminator_stats = {
                **self.last_discriminator_stats,
                **validity_stats,
                "D_updated": 0.0,
                "D_realism_updated": 0.0,
                "D_style_updated": 0.0,
            }
            return
        discriminator_sequences = self._select_valid_discriminator_sequences(
            discriminator_sequences
        )
        if self.discriminator is None or discriminator_sequences is None:
            self.last_discriminator_stats = {**validity_stats, "D_updated": 0.0}
            return

        stats = {**validity_stats, "D_updated": 0.0}
        for _ in range(max(1, self.discriminator_updates_per_iter)):
            generated_motion = discriminator_sequences["generated_motion"].detach()
            style_motion = discriminator_sequences["style_motion"].detach().clone()
            style_motion.requires_grad_(
                realism_update_due and self.discriminator_r1_coef > 0.0
            )
            style_labels = self._get_sequence_style_labels(
                discriminator_sequences
            )
            clip_indices = self._get_sequence_style_clip_indices(
                discriminator_sequences
            )
            style_validation_mask = self._real_only_style_validation_mask(
                clip_indices,
                self.discriminator_style_validation_modulus,
            )
            style_training_mask = ~style_validation_mask
            if self.discriminator.num_style_labels < 2:
                raise ValueError(
                    "Motion style discrimination requires at least two labels"
                )
            if not style_training_mask.any() or not style_validation_mask.any():
                self.last_discriminator_stats = {
                    **validity_stats,
                    "D_updated": 0.0,
                    "D_style_training_fraction": (
                        style_training_mask.float().mean().item()
                    ),
                    "D_style_validation_fraction": (
                        style_validation_mask.float().mean().item()
                    ),
                }
                return

            with self._discriminator_attention_context():
                real_logits, real_style_logits = (
                    self.discriminator.forward_heads(style_motion)
                )
                fake_logits = self.discriminator.forward_realism_logits(
                    generated_motion
                )
                target_style_logits = real_style_logits.gather(
                    1, style_labels.unsqueeze(1)
                ).squeeze(1)
                target_style_mask = F.one_hot(
                    style_labels,
                    num_classes=self.discriminator.num_style_labels,
                ).bool()
                max_wrong_style_logits = real_style_logits.masked_fill(
                    target_style_mask, -torch.inf
                ).max(dim=1).values
                style_margins = (
                    target_style_logits - max_wrong_style_logits
                )
                loss_real = self._adv_loss(real_logits, 1.0)
                loss_fake = self._adv_loss(fake_logits, 0.0)
                realism_loss = loss_real + loss_fake
                style_ce_loss = F.cross_entropy(
                    real_style_logits[style_training_mask],
                    style_labels[style_training_mask],
                )
                style_margin_loss = F.relu(
                    self.discriminator_style_margin
                    - style_margins[style_training_mask]
                ).mean()
                loss_reg = (
                    self._r1_reg(real_logits, style_motion)
                    if realism_update_due
                    and self.discriminator_r1_coef > 0.0
                    else torch.zeros_like(loss_real)
                )
                discriminator_loss = real_logits.new_zeros(())
                if realism_update_due:
                    discriminator_loss = (
                        discriminator_loss
                        + realism_loss
                        + self.discriminator_r1_coef * loss_reg
                    )
                if style_update_due:
                    discriminator_loss = (
                        discriminator_loss
                        + self.discriminator_style_ce_coef * style_ce_loss
                        + self.discriminator_style_margin_coef
                        * style_margin_loss
                    )

                real_accuracy = (real_logits > 0).float().mean()
                fake_accuracy = (fake_logits < 0).float().mean()
                if self.multi_gpu:
                    for accuracy in (real_accuracy, fake_accuracy):
                        dist.all_reduce(accuracy, op=dist.ReduceOp.SUM)
                        accuracy /= self.multi_gpu_size

                real_ranking_stats = self._style_head_ranking_stats(
                    real_style_logits,
                    style_labels,
                    "real_",
                    include_per_label=True,
                )
                style_train_stats = self._style_head_ranking_stats(
                    real_style_logits[style_training_mask],
                    style_labels[style_training_mask],
                    "style_train_",
                    include_per_label=False,
                )
                style_validation_stats = self._style_head_ranking_stats(
                    real_style_logits[style_validation_mask],
                    style_labels[style_validation_mask],
                    "style_validation_",
                    include_per_label=True,
                )

            if not torch.isfinite(discriminator_loss):
                print("[PPO] Non-finite discriminator loss detected; skipping discriminator step.")
                continue

            self.discriminator_optimizer.zero_grad()
            discriminator_loss.backward()
            self._all_reduce_module_grads(self.discriminator)
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.max_grad_norm)
            self.discriminator_optimizer.step()
            self._discriminator_has_been_updated = True

            stats = {
                **validity_stats,
                "D_updated": 1.0,
                "D_realism_updated": float(realism_update_due),
                "D_style_updated": float(style_update_due),
                "D_loss": discriminator_loss.item(),
                "D_real": loss_real.item(),
                "D_fake": loss_fake.item(),
                "D_realism_loss": realism_loss.item(),
                "D_style_ce": style_ce_loss.item(),
                "D_style_margin_loss": style_margin_loss.item(),
                "D_reg": loss_reg.item(),
                "real_logits": real_logits.mean().item(),
                "fake_logits": fake_logits.mean().item(),
                "style_target_logits": target_style_logits.mean().item(),
                "style_max_wrong_logits": max_wrong_style_logits.mean().item(),
                "real_accuracy": real_accuracy.item(),
                "fake_accuracy": fake_accuracy.item(),
                "real_conditional_accuracy": style_validation_stats[
                    "style_validation_head_selection_accuracy"
                ],
                "D_style_training_fraction": style_training_mask.float().mean().item(),
                "D_style_validation_fraction": style_validation_mask.float().mean().item(),
                "logit_gap": (real_logits.mean() - fake_logits.mean()).item(),
                **real_ranking_stats,
                **style_train_stats,
                **style_validation_stats,
            }
        self.last_discriminator_stats = stats

    def _add_discriminator_rewards(self, current_learning_iteration):
        if not self.use_discriminator or self.storage is None:
            return
        if (
            self.discriminator_reward_start_coef == 0.0
            and self.discriminator_reward_coef == 0.0
            and self.discriminator_realism_reward_coef == 0.0
            and self.discriminator_recon_coef == 0.0
            and self.discriminator_cycle_content_coef == 0.0
            and self.discriminator_cycle_style_coef == 0.0
        ):
            return

        all_discriminator_sequences = self.storage.get_discriminator_sequences(self.discriminator_sequence_length)
        if all_discriminator_sequences is None:
            return
        self._ensure_discriminator(all_discriminator_sequences)
        if self.discriminator is None:
            return

        sequence_valid = self._get_discriminator_sequence_validity(all_discriminator_sequences)
        discriminator_sequences = self._select_valid_discriminator_sequences(all_discriminator_sequences)
        if discriminator_sequences is None:
            return

        generated_motion = discriminator_sequences["generated_motion"]
        content_motion = discriminator_sequences.get("content_motion", None)
        style_motion = discriminator_sequences.get("style_motion", None)
        content_token_motion = discriminator_sequences.get("content_token_motion", None)
        style_token_motion = discriminator_sequences.get("style_token_motion", None)
        style_labels = self._get_sequence_style_labels(discriminator_sequences)

        sequence_rewards = torch.zeros(generated_motion.shape[0], device=self.device)
        reward_stats = {}
        was_training = self.discriminator.training
        self.discriminator.eval()
        with torch.no_grad():
            if (
                self.discriminator_reward_start_coef != 0.0
                or self.discriminator_reward_coef != 0.0
                or self.discriminator_realism_reward_coef != 0.0
            ):
                real_realism_logits, real_style_logits = (
                    self.discriminator.forward_heads(style_motion)
                )
                real_target_style_logits = real_style_logits.gather(
                    1, style_labels.unsqueeze(1)
                ).squeeze(1)
                real_target_mask = F.one_hot(
                    style_labels,
                    num_classes=real_style_logits.shape[1],
                ).bool()
                real_max_wrong_style_logits = real_style_logits.masked_fill(
                    real_target_mask, -torch.inf
                ).max(dim=1).values
                clip_indices = self._get_sequence_style_clip_indices(
                    discriminator_sequences
                )
                style_validation_mask = self._real_only_style_validation_mask(
                    clip_indices,
                    self.discriminator_style_validation_modulus,
                )
                real_accuracy_tensor = (
                    real_realism_logits > 0
                ).float().mean()
                validation_margins = (
                    real_target_style_logits
                    - real_max_wrong_style_logits
                )[style_validation_mask]
                style_validation_accuracy_tensor = (
                    validation_margins > 0
                ).float().mean()
                style_validation_margin_tensor = validation_margins.mean()
                if self.multi_gpu:
                    for metric in (
                        real_accuracy_tensor,
                        style_validation_accuracy_tensor,
                        style_validation_margin_tensor,
                    ):
                        dist.all_reduce(metric, op=dist.ReduceOp.SUM)
                        metric /= self.multi_gpu_size
                real_accuracy = float(real_accuracy_tensor.item())
                style_validation_accuracy = float(
                    style_validation_accuracy_tensor.item()
                )
                style_validation_margin = float(
                    style_validation_margin_tensor.item()
                )
                (
                    effective_coef,
                    training_iteration,
                    relative_iteration,
                    ramp_fraction,
                    reward_ready,
                ) = (
                    self._motion_discriminator_reward_coef(
                        current_learning_iteration,
                        real_accuracy,
                        style_validation_accuracy,
                        style_validation_margin,
                    )
                )
                fake_realism_logits, fake_style_logits = (
                    self.discriminator.forward_heads(generated_motion)
                )
                target_logits = fake_style_logits.gather(
                    1, style_labels.unsqueeze(1)
                ).squeeze(1)
                wrong_logits = fake_style_logits.masked_fill(
                    real_target_mask, -torch.inf
                )
                max_wrong_logits = wrong_logits.max(dim=1).values
                logsumexp_wrong_logits = torch.logsumexp(
                    wrong_logits, dim=1
                )
                conditional_score = (
                    target_logits - logsumexp_wrong_logits
                )
                style_reward = F.logsigmoid(conditional_score)
                realism_reward = -F.binary_cross_entropy_with_logits(
                    fake_realism_logits,
                    torch.ones_like(fake_realism_logits),
                    reduction="none",
                )
                realism_effective_coef = (
                    self.discriminator_realism_reward_coef * ramp_fraction
                    if reward_ready
                    else 0.0
                )
                sequence_rewards += (
                    effective_coef * style_reward
                    + realism_effective_coef * realism_reward
                )
                reward_stats["G_adv_reward"] = style_reward.mean().item()
                reward_stats["G_style_reward"] = style_reward.mean().item()
                reward_stats["G_realism_reward"] = realism_reward.mean().item()
                reward_stats["G_conditional_score"] = conditional_score.mean().item()
                reward_stats["G_fake_logits"] = target_logits.mean().item()
                reward_stats["G_target_wrong_margin"] = (
                    target_logits - max_wrong_logits
                ).mean().item()
                reward_stats["G_head_selection_accuracy"] = (
                    target_logits > max_wrong_logits
                ).float().mean().item()
                reward_stats["G_reward_effective_coef"] = effective_coef
                reward_stats["G_realism_reward_effective_coef"] = (
                    realism_effective_coef
                )
                reward_stats["G_reward_ramp_fraction"] = ramp_fraction
                reward_stats["G_reward_ready"] = float(reward_ready)
                reward_stats["G_reward_real_accuracy"] = real_accuracy
                reward_stats["G_reward_style_validation_accuracy"] = (
                    style_validation_accuracy
                )
                reward_stats["G_reward_style_validation_margin"] = (
                    style_validation_margin
                )
                reward_stats["G_reward_training_iteration"] = float(
                    training_iteration
                )
                reward_stats["G_reward_stage_iteration"] = float(
                    relative_iteration
                )

            if self.discriminator_recon_coef != 0.0:
                recon_field_names = (
                    "reconstruction_motion",
                    "generated_reconstruction_motion",
                    "gen_recon_motion",
                )
                reconstruction_motion = self._get_first_available(discriminator_sequences, recon_field_names)
                if reconstruction_motion is None:
                    self._warn_missing_discriminator_reward_field("reconstruction", recon_field_names)
                elif content_token_motion is None or content_token_motion.shape != reconstruction_motion.shape:
                    self._warn_missing_discriminator_reward_field("reconstruction_target", ("content_token_motion",))
                else:
                    recon_error = self._masked_sequence_l2_error(
                        reconstruction_motion,
                        content_token_motion,
                    )
                    sequence_rewards -= self.discriminator_recon_coef * recon_error
                    reward_stats["G_recon"] = recon_error.mean().item()

            if self.discriminator_cycle_content_coef != 0.0:
                cycle_content_field_names = (
                    "cycle_content_motion",
                    "generated_cycle_content_motion",
                    "gen_cycle_content_motion",
                )
                cycle_content_motion = self._get_first_available(discriminator_sequences, cycle_content_field_names)
                if cycle_content_motion is None:
                    self._warn_missing_discriminator_reward_field("cycle_content", cycle_content_field_names)
                elif content_token_motion is None or content_token_motion.shape != cycle_content_motion.shape:
                    self._warn_missing_discriminator_reward_field("cycle_content_target", ("content_token_motion",))
                else:
                    cycle_content_error = self._masked_sequence_l2_error(
                        cycle_content_motion,
                        content_token_motion,
                    )
                    sequence_rewards -= self.discriminator_cycle_content_coef * cycle_content_error
                    reward_stats["G_cyc-c"] = cycle_content_error.mean().item()

            if self.discriminator_cycle_style_coef != 0.0:
                cycle_style_motion = discriminator_sequences.get("cycle_style_motion", None)
                if cycle_style_motion is None:
                    self._warn_missing_discriminator_reward_field("cycle_style", ("cycle_style_motion",))
                elif style_token_motion is None or style_token_motion.shape != cycle_style_motion.shape:
                    self._warn_missing_discriminator_reward_field("cycle_style_target", ("style_token_motion",))
                else:
                    style_error = self._masked_sequence_l2_error(
                        cycle_style_motion,
                        style_token_motion,
                    )
                    sequence_rewards -= self.discriminator_cycle_style_coef * style_error
                    reward_stats["G_cyc-s"] = style_error.mean().item()

        if was_training:
            self.discriminator.train()
        if len(reward_stats) > 0:
            reward_stats["G_sequence_reward"] = sequence_rewards.mean().item()
            reward_stats["reward_valid_sequence_fraction"] = sequence_valid.float().mean().item()
            self.last_discriminator_stats.update(reward_stats)
        all_sequence_rewards = sequence_rewards.new_zeros(sequence_valid.shape[0])
        all_sequence_rewards[sequence_valid] = sequence_rewards
        self.storage.add_discriminator_sequence_rewards(all_sequence_rewards, self.discriminator_sequence_length)
    
    def switch_to_rl(self):
        self.bc_loss_coef = 0.0
        self.actor_loss_mul = 1.0

    def update(self, current_learning_iteration):
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_bc_loss = 0
        mean_bounds_loss = 0
        mean_auxiliary_action_reconstruction_loss = 0
        mean_auxiliary_recon_loss = 0
        mean_auxiliary_cycle_content_loss = 0
        mean_auxiliary_cycle_style_loss = 0
        mean_auxiliary_style_contrastive_loss = 0
        mean_weighted_auxiliary_style_contrastive_loss = 0
        mean_effective_style_contrastive_coef = 0
        mean_auxiliary_motion_residual_contrastive_loss = 0
        mean_weighted_motion_contrastive_loss = 0
        mean_effective_motion_contrastive_coef = 0
        mean_auxiliary_style_norm_loss = 0
        mean_latent_discriminator_stats = {}
        latent_discriminator_stat_counts = {}
        num_latent_discriminator_updates = 0
        style_auxiliary_stat_names = (
            "style_auxiliary_valid_fraction",
            "style_contrastive_loss",
            "style_contrastive_active_fraction",
            "style_contrastive_pair_fraction",
            "style_contrastive_infonce",
            "style_contrastive_positive_loss",
            "style_contrastive_generated_anchor_loss",
            "style_contrastive_generated_anchor_accuracy",
            "style_contrastive_residual_prototype_loss",
            "style_contrastive_residual_prototype_accuracy",
            "style_contrastive_target_anchor_margin_loss",
            "style_contrastive_target_anchor_similarity",
            "style_contrastive_max_wrong_anchor_similarity",
            "style_contrastive_target_wrong_anchor_margin",
            "style_contrastive_target_anchor_attraction_loss",
            "style_contrastive_weighted_target_anchor_attraction_loss",
            "style_contrastive_residual_norm_ratio_loss",
            "style_contrastive_weighted_residual_norm_ratio_loss",
            "style_contrastive_generated_to_real_residual_norm_ratio",
            "style_reference_supcon_loss",
            "style_reference_weighted_supcon_loss",
            "style_reference_supcon_accuracy",
            "style_reference_supcon_pair_fraction",
            "motion_residual_contrastive_loss",
            "motion_residual_contrastive_infonce",
            "motion_residual_positive_distance",
            "motion_residual_contrastive_accuracy",
            "motion_residual_target_wrong_margin",
            "motion_residual_pair_fraction",
            "motion_residual_rms",
            "motion_residual_anchor_count",
            "motion_reference_target_attraction",
            "motion_reference_anchor_margin",
            "motion_reference_residual_norm",
            "motion_reference_accuracy",
            "motion_reference_target_wrong_margin",
            "motion_reference_generated_to_real_norm_ratio",
            "motion_reference_valid_fraction",
            "motion_reference_real_rms",
            "action_reconstruction_anchor_count",
            "style_anchor_real_loo_loss",
            "style_anchor_real_loo_accuracy",
            "style_anchor_real_loo_valid_fraction",
            "style_anchor_reference_loo_loss",
            "style_anchor_reference_loo_accuracy",
            "style_anchor_reference_loo_valid_fraction",
            "style_anchor_within_class_cosine",
            "style_anchor_max_interclass_cosine",
            "style_anchor_chance_accuracy",
            "style_anchor_min_clips_per_class",
            "style_anchor_channel_scale_p50",
            "style_anchor_channel_scale_p99",
            "style_anchor_channel_scale_max",
            "style_anchor_reference_only_fraction",
            "style_positive_cosine_distance",
            "style_negative_cosine_distance",
            "generated_latent_rms_p99",
            "generated_latent_nonfinite_fraction",
            "content_latent_rms_p99",
            "content_latent_nonfinite_fraction",
            "real_latent_rms_p99",
            "real_latent_nonfinite_fraction",
            "feature_content_post_reset_link_position_rms_p99",
            "feature_content_post_reset_link_position_rms_max",
            "generated_to_target_latent_rms_ratio",
            "generated_residual_rms",
            "style_norm_anchor_loss",
            "latent_d_generated_style_residual_rms",
            "latent_d_real_style_residual_rms",
            "latent_d_reference_center_rms",
            "latent_d_reference_class_fraction",
        )
        maximum_stat_names = {
            "feature_content_post_reset_link_position_rms_max"
        }
        mean_style_auxiliary_stats = {
            name: (-float("inf") if name in maximum_stat_names else 0.0)
            for name in style_auxiliary_stat_names
        }
        mean_auxiliary_total_loss = 0
        use_style_auxiliary_losses = (
            self.auxiliary_action_reconstruction_loss_coef != 0.0
            or self.auxiliary_recon_loss_coef != 0.0
            or self.auxiliary_cycle_content_loss_coef != 0.0
            or self.auxiliary_cycle_style_loss_coef != 0.0
            or self.auxiliary_style_consistency_loss_coef != 0.0
            or self.auxiliary_style_contrastive_loss_coef != 0.0
            or self.auxiliary_motion_residual_contrastive_loss_coef != 0.0
            or self.auxiliary_style_norm_loss_coef != 0.0
            or self.use_latent_discriminator
        ) and hasattr(self.actor_critic, "compute_style_auxiliary_losses")
        if self.auxiliary_style_contrastive_loss_coef == 0.0:
            self._effective_style_contrastive_loss_coef = 0.0
            self._style_contrastive_plateau_active = False
        if self.auxiliary_action_reconstruction_loss_coef > 0.0:
            self._load_action_reconstruction_teacher()
        self._sync_motion_contrastive_state()
        self.last_auxiliary_loss_stats = {}
        self.last_latent_discriminator_stats = {}
        self.last_style_sensitivity_stats = {}
        self.last_style_gradient_stats = {}
        if self.use_latent_discriminator:
            self._sync_latent_schedule_state()
            latent_adversarial_coef, latent_stage2_iteration = self._latent_adversarial_coef(
                current_learning_iteration
            )
        else:
            latent_adversarial_coef, latent_stage2_iteration = 0.0, 0
        sensitivity_recorded = False
        gradient_stats_recorded = False
        self._sync_optimizer_learning_rates(current_learning_iteration)
        if self.actor_critic.is_recurrent:
            generator = self.storage.reccurent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        
        if current_learning_iteration == self.switch_to_rl_after:
            self.switch_to_rl()

        # for obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
        #     old_mu_batch, old_sigma_batch, hid_states_batch, masks_batch in generator:
        for obs_batch, actions_batch, target_values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, \
            old_mu_batch, old_sigma_batch, teacher_actions_batch, teacher_values_batch, \
            hid_states_batch, masks_batch, auxiliary_obs_batch in generator:


                self.actor_critic.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                value_batch = self.actor_critic.evaluate(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
                mu_batch = self.actor_critic.action_mean
                sigma_batch = self.actor_critic.action_std
                entropy_batch = self.actor_critic.entropy

                # KL
                if self.desired_kl != None and self.schedule == 'adaptive':
                    with torch.inference_mode():
                        kl = torch.sum(
                            torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
                        kl_mean = torch.mean(kl)
                    if self.multi_gpu:
                        # compute the average KL over all GPUs
                        dist.all_reduce(kl_mean, op=dist.ReduceOp.SUM)
                        kl_mean = kl_mean / self.multi_gpu_size

                    # only do LR updates on process 0 in multi GPU scenario
                    if not self.multi_gpu or self.multi_gpu_rank == 0:
                        # if kl_mean > self.desired_kl * 2.0:
                        #     self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        # elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        #     self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                        factor = 1.2
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / factor)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * factor)

                        self._sync_optimizer_learning_rates(current_learning_iteration)

                    # broadcast computed learning rate from process 0 (where calculation took place) to the rest 
                    if self.multi_gpu:
                        learning_rate_tensor = torch.tensor([self.learning_rate], device=self.device)
                        dist.broadcast(learning_rate_tensor, 0)
                        self.learning_rate = learning_rate_tensor.item()
                        self._sync_optimizer_learning_rates(current_learning_iteration)


                # Surrogate loss
                ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
                surrogate = -torch.squeeze(advantages_batch) * ratio
                surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio, 1.0 - self.clip_param,
                                                                                1.0 + self.clip_param)
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # BC loss
                if self.bc_loss_coef > 0.0 and self.bc_policy_loaded:

                    mu_student = self.actor_critic.action_mean

                    # todo -- possibly sample from student so BC can set sigma student as well
                    sigma_student = self.actor_critic.action_std

                    # sigma_teacher = torch.ones_like(sigma_student) * self.bc_policy.std.detach()
                    sigma_teacher = self.get_teacher_std(obs_batch)

                    if self.clip_teacher_actions:
                        teacher_actions_batch = torch.clip(teacher_actions_batch, -self.clip_actions_threshold, self.clip_actions_threshold)

                    bc_loss = (teacher_actions_batch - mu_student).pow(2).sum(dim=-1).mean() + (sigma_student - sigma_teacher).pow(2).sum(dim=-1).mean()# + (teacher_values_batch - value_batch).pow(2).mean()

                else:
                    bc_loss = torch.zeros_like(surrogate_loss)


                # Value function loss
                if self.use_clipped_value_loss:
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param,
                                                                                                    self.clip_param)
                    value_losses = (value_batch - returns_batch).pow(2)
                    value_losses_clipped = (value_clipped - returns_batch).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (returns_batch - value_batch).pow(2).mean()
                
                # clip_value = 6.0
                if self.bounds_loss_coef > 0.0:
                    clip_actions_value = self.clip_actions_threshold
                    clipped_actions = torch.clamp(mu_batch, -clip_actions_value, clip_actions_value)
                    bounds_loss = torch.sum(torch.abs(clipped_actions - mu_batch), dim=-1).mean()
                else:
                    bounds_loss = torch.zeros_like(surrogate_loss)

                auxiliary_action_reconstruction_loss = torch.zeros_like(surrogate_loss)
                auxiliary_recon_loss = torch.zeros_like(surrogate_loss)
                auxiliary_cycle_content_loss = torch.zeros_like(surrogate_loss)
                auxiliary_cycle_style_loss = torch.zeros_like(surrogate_loss)
                auxiliary_style_consistency_loss = torch.zeros_like(surrogate_loss)
                auxiliary_style_contrastive_loss = torch.zeros_like(surrogate_loss)
                auxiliary_motion_residual_contrastive_loss = torch.zeros_like(
                    surrogate_loss
                )
                auxiliary_style_norm_loss = torch.zeros_like(surrogate_loss)
                latent_adversarial_loss = torch.zeros_like(surrogate_loss)
                style_auxiliary_stats = {
                    name: torch.zeros_like(surrogate_loss)
                    for name in style_auxiliary_stat_names
                }
                if use_style_auxiliary_losses:
                    style_auxiliary_obs = dict(obs_batch)
                    if auxiliary_obs_batch is not None:
                        style_auxiliary_obs.update(auxiliary_obs_batch)
                    auxiliary_losses = self.actor_critic.compute_style_auxiliary_losses(
                        style_auxiliary_obs,
                        motion_residual_batch_size=self.auxiliary_motion_residual_batch_size,
                        motion_residual_target_attraction_coef=self.auxiliary_motion_residual_target_attraction_coef,
                        motion_residual_anchor_margin_coef=self.auxiliary_motion_residual_anchor_margin_coef,
                        motion_residual_anchor_margin=self.auxiliary_motion_residual_anchor_margin,
                        motion_residual_norm_coef=self.auxiliary_motion_residual_norm_coef,
                        action_reconstruction_teacher=self.action_reconstruction_teacher,
                        compute_reconstruction=self.auxiliary_recon_loss_coef != 0.0,
                        compute_cycle_content=self.auxiliary_cycle_content_loss_coef != 0.0,
                        compute_cycle_style=self.auxiliary_cycle_style_loss_coef != 0.0,
                        compute_latent_contrastive=self.auxiliary_style_contrastive_loss_coef != 0.0,
                        compute_style_consistency=self.auxiliary_style_consistency_loss_coef != 0.0,
                        compute_latent_discriminator=self.use_latent_discriminator,
                        contrastive_temperature=self.auxiliary_style_contrastive_temperature,
                        contrastive_anchor_margin=(
                            self.auxiliary_style_contrastive_anchor_margin
                        ),
                        contrastive_target_attraction_coef=(
                            self.auxiliary_style_contrastive_target_attraction_coef
                        ),
                        contrastive_residual_norm_coef=(
                            self.auxiliary_style_contrastive_residual_norm_coef
                        ),
                        reference_supcon_coef=(
                            self.auxiliary_style_reference_supcon_coef
                        ),
                        motion_residual_contrastive_temperature=(
                            self.auxiliary_motion_residual_contrastive_temperature
                        ),
                        motion_residual_positive_distance_coef=(
                            self.auxiliary_motion_residual_positive_distance_coef
                        ),
                        compute_motion_residual_contrastive=(
                            self.auxiliary_motion_residual_contrastive_loss_coef
                            != 0.0
                        ),
                    )
                    auxiliary_action_reconstruction_loss = auxiliary_losses.get(
                        "action_reconstruction", auxiliary_action_reconstruction_loss
                    )
                    auxiliary_recon_loss = auxiliary_losses.get("recon", auxiliary_recon_loss)
                    auxiliary_cycle_content_loss = auxiliary_losses.get("cycle_content", auxiliary_cycle_content_loss)
                    auxiliary_cycle_style_loss = auxiliary_losses.get("cycle_style", auxiliary_cycle_style_loss)
                    auxiliary_style_consistency_loss = auxiliary_losses.get("style_consistency", auxiliary_style_consistency_loss)
                    auxiliary_style_contrastive_loss = auxiliary_losses.get(
                        "style_contrastive", auxiliary_style_contrastive_loss
                    )
                    auxiliary_motion_residual_contrastive_loss = (
                        auxiliary_losses.get(
                            "motion_residual_contrastive",
                            auxiliary_motion_residual_contrastive_loss,
                        )
                    )
                    auxiliary_style_norm_loss = auxiliary_losses.get(
                        "style_norm_anchor", auxiliary_style_norm_loss
                    )
                    style_auxiliary_stats = {
                        name: auxiliary_losses.get(name, default_value)
                        for name, default_value in style_auxiliary_stats.items()
                    }
                    if self.use_latent_discriminator:
                        generated_latent = auxiliary_losses.get(
                            "latent_generated_style_residual"
                        )
                        real_latent = auxiliary_losses.get(
                            "latent_real_style_residual"
                        )
                        style_labels = auxiliary_losses.get("latent_style_label")
                        if generated_latent is None or real_latent is None or style_labels is None:
                            raise ValueError(
                                "Latent discriminator requires generated/reference style "
                                "residuals and style_label"
                            )
                        style_labels = style_labels.long().reshape(-1)
                        # A very small minibatch can, in principle, consist
                        # entirely of reset transitions.  Those samples are
                        # intentionally filtered by ActorCritic; skip latent-D
                        # work instead of reducing an empty label tensor.
                        if style_labels.numel() > 0:
                            num_style_labels = self._get_style_label_count(
                                style_auxiliary_obs, style_labels
                            )
                            self._ensure_latent_discriminator(
                                generated_latent,
                                style_labels,
                                style_label_count=num_style_labels,
                            )
                            if (
                                style_labels.min() < 0
                                or style_labels.max()
                                >= self.latent_discriminator.num_style_labels
                            ):
                                raise ValueError(
                                    "Invalid style_label for latent discriminator"
                                )
                            (
                                generated_latent_d_input,
                                real_latent_d_input,
                                latent_input_stats,
                            ) = self._standardize_latent_discriminator_inputs(
                                generated_latent, real_latent
                            )
                            latent_d_stats = {}
                            if (
                                self._latent_discriminator_minibatch_step
                                % self.latent_discriminator_update_interval
                                == 0
                            ):
                                latent_d_stats = self._update_latent_discriminator(
                                    generated_latent_d_input,
                                    real_latent_d_input,
                                    style_labels,
                                )
                                num_latent_discriminator_updates += 1
                            self._latent_discriminator_minibatch_step += 1
                            (
                                latent_adversarial_loss,
                                latent_g_stats,
                            ) = self._compute_latent_actor_losses(
                                generated_latent_d_input,
                                style_labels,
                            )
                            for name, value in {
                                **latent_d_stats,
                                **latent_g_stats,
                                **latent_input_stats,
                            }.items():
                                mean_latent_discriminator_stats[name] = (
                                    mean_latent_discriminator_stats.get(name, 0.0)
                                    + float(value.item())
                                )
                                latent_discriminator_stat_counts[name] = (
                                    latent_discriminator_stat_counts.get(name, 0) + 1
                                )

                    if not sensitivity_recorded and hasattr(
                        self.actor_critic, "compute_style_action_sensitivity"
                    ):
                        sensitivity_observations = dict(obs_batch)
                        if auxiliary_obs_batch is not None:
                            sensitivity_observations.update(auxiliary_obs_batch)
                        sensitivity_stats = self.actor_critic.compute_style_action_sensitivity(
                            sensitivity_observations,
                            sensitivity_observations.get("style_label"),
                            sensitivity_observations.get("style_content_id"),
                        )
                        self.last_style_sensitivity_stats = {
                            name: float(value.item())
                            for name, value in sensitivity_stats.items()
                        }
                        sensitivity_recorded = True
                contrastive_coef_for_step = (
                    self._effective_style_contrastive_loss_coef
                )
                motion_coef_for_step = self._effective_motion_contrastive_loss_coef
                auxiliary_total_loss = (
                    self.auxiliary_action_reconstruction_loss_coef * auxiliary_action_reconstruction_loss
                    + self.auxiliary_recon_loss_coef * auxiliary_recon_loss
                    + self.auxiliary_cycle_content_loss_coef * auxiliary_cycle_content_loss
                    + self.auxiliary_cycle_style_loss_coef * auxiliary_cycle_style_loss
                    + self.auxiliary_style_consistency_loss_coef * auxiliary_style_consistency_loss
                    + contrastive_coef_for_step * auxiliary_style_contrastive_loss
                    + motion_coef_for_step
                    * auxiliary_motion_residual_contrastive_loss
                    + self.auxiliary_style_norm_loss_coef * auxiliary_style_norm_loss
                    + latent_adversarial_coef * latent_adversarial_loss
                )

                should_record_gradients = (
                    self.style_gradient_monitor_interval > 0
                    and current_learning_iteration % self.style_gradient_monitor_interval == 0
                    and not gradient_stats_recorded
                )
                if should_record_gradients:
                    self.last_style_gradient_stats = self._compute_style_gradient_stats({
                        "ppo_surrogate": (surrogate_loss, self.actor_loss_mul),
                        "action_reconstruction": (
                            auxiliary_action_reconstruction_loss, self.auxiliary_action_reconstruction_loss_coef
                        ),
                        "recon": (auxiliary_recon_loss, self.auxiliary_recon_loss_coef),
                        "cycle_content": (
                            auxiliary_cycle_content_loss,
                            self.auxiliary_cycle_content_loss_coef,
                        ),
                        "cycle_style": (
                            auxiliary_cycle_style_loss,
                            self.auxiliary_cycle_style_loss_coef,
                        ),
                        "style_contrastive": (
                            auxiliary_style_contrastive_loss,
                            contrastive_coef_for_step,
                        ),
                        "motion_residual_contrastive": (
                            auxiliary_motion_residual_contrastive_loss,
                            motion_coef_for_step,
                        ),
                        "style_norm_anchor": (
                            auxiliary_style_norm_loss,
                            self.auxiliary_style_norm_loss_coef,
                        ),
                        "latent_adversarial": (
                            latent_adversarial_loss,
                            latent_adversarial_coef,
                        ),
                    })
                    ppo_gradient_norm = self.last_style_gradient_stats.get(
                        "ppo_surrogate_weighted", 0.0
                    )
                    self.last_style_gradient_stats["motion_residual_contrastive_to_ppo_ratio"] = (
                        self.last_style_gradient_stats.get("motion_residual_contrastive_weighted", 0.0)
                        / max(ppo_gradient_norm, 1e-12)
                    )
                    self.last_style_gradient_stats["action_reconstruction_to_ppo_ratio"] = (
                        self.last_style_gradient_stats.get("action_reconstruction_weighted", 0.0)
                        / max(ppo_gradient_norm, 1e-12)
                    )
                    contrastive_gradient_norm = self.last_style_gradient_stats.get(
                        "style_contrastive_raw", 0.0
                    )
                    generated_anchor_accuracy = float(
                        style_auxiliary_stats[
                            "style_contrastive_generated_anchor_accuracy"
                        ].item()
                    )
                    target_wrong_margin = float(
                        style_auxiliary_stats[
                            "style_contrastive_target_wrong_anchor_margin"
                        ].item()
                    )
                    next_contrastive_coef, plateau_active = (
                        self._adaptive_style_contrastive_coefficient(
                            self.auxiliary_style_contrastive_loss_coef,
                            contrastive_coef_for_step,
                            ppo_gradient_norm,
                            contrastive_gradient_norm,
                            generated_anchor_accuracy,
                            target_wrong_margin,
                            self.auxiliary_style_contrastive_adaptive_gradient_ratio,
                            self.auxiliary_style_contrastive_plateau_accuracy_threshold,
                            self.auxiliary_style_contrastive_plateau_margin_threshold,
                            self.auxiliary_style_contrastive_adaptive_max_coef,
                            self.auxiliary_style_contrastive_adaptive_smoothing,
                        )
                    )
                    if self.multi_gpu:
                        controller_state = torch.tensor(
                            [next_contrastive_coef, float(plateau_active)],
                            device=self.device,
                        )
                        dist.broadcast(controller_state, 0)
                        next_contrastive_coef = float(controller_state[0].item())
                        plateau_active = bool(controller_state[1].item())
                    achieved_ratio = (
                        contrastive_coef_for_step * contrastive_gradient_norm
                        / max(ppo_gradient_norm, 1e-12)
                    )
                    self.last_style_gradient_stats.update({
                        "style_contrastive_effective_coef": float(
                            contrastive_coef_for_step
                        ),
                        "style_contrastive_next_coef": float(
                            next_contrastive_coef
                        ),
                        "style_contrastive_plateau_active": float(
                            plateau_active
                        ),
                        "style_contrastive_achieved_gradient_ratio": float(
                            achieved_ratio
                        ),
                        "style_contrastive_target_gradient_ratio": float(
                            self.auxiliary_style_contrastive_adaptive_gradient_ratio
                        ),
                    })
                    self._effective_style_contrastive_loss_coef = (
                        next_contrastive_coef
                    )
                    self._style_contrastive_plateau_active = plateau_active
                    self._update_motion_contrastive_coefficient(
                        motion_coef_for_step, style_auxiliary_stats
                    )
                    gradient_stats_recorded = True

                loss = self.actor_loss_mul * (surrogate_loss
                    - self.entropy_coef * entropy_batch.mean()) \
                    + self.value_loss_coef * value_loss \
                    + self.bc_loss_coef * bc_loss \
                    + self.bounds_loss_coef * bounds_loss \
                    + auxiliary_total_loss

                if not torch.isfinite(loss):
                    print("[PPO] Non-finite loss detected; skipping optimizer step for this mini-batch.")
                    continue

                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()

                if self.multi_gpu:
                    # from RL-Games
                    # batch allreduce ops: see https://github.com/entity-neural-network/incubator/pull/220
                    all_grads_list = []
                    for param in self.actor_critic.parameters():
                        if param.grad is not None:
                            all_grads_list.append(param.grad.view(-1))
                    all_grads = torch.cat(all_grads_list)
                    # sum grads on each gpu
                    dist.all_reduce(all_grads, op=dist.ReduceOp.SUM)
                    offset = 0
                    for param in self.actor_critic.parameters():
                        if param.grad is not None:
                            # copy data back from shared buffer
                            param.grad.data.copy_(
                                all_grads[offset : offset + param.numel()].view_as(param.grad.data) / self.multi_gpu_size
                            )
                            offset += param.numel()

                has_nonfinite_grad = False
                for param in self.actor_critic.parameters():
                    if param.grad is not None and not torch.isfinite(param.grad).all():
                        has_nonfinite_grad = True
                        break

                if has_nonfinite_grad:
                    print("[PPO] Non-finite gradient detected; skipping optimizer step for this mini-batch.")
                    self.optimizer.zero_grad(set_to_none=True)
                    continue

                nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # Protect action std from NaN/Inf pollution in long runs.
                with torch.no_grad():
                    if hasattr(self.actor_critic, 'std'):
                        std = self.actor_critic.std.data
                        if not torch.isfinite(std).all():
                            print("[PPO] actor_critic.std became non-finite; resetting invalid entries to 1.0.")
                            std = torch.nan_to_num(std, nan=1.0, posinf=1.0, neginf=1.0)
                        self.actor_critic.std.data.copy_(std.clamp_(1e-3, 10.0))

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()
                mean_bc_loss += bc_loss.item()
                mean_bounds_loss += bounds_loss.item()
                mean_auxiliary_action_reconstruction_loss += auxiliary_action_reconstruction_loss.item()
                mean_auxiliary_recon_loss += auxiliary_recon_loss.item()
                mean_auxiliary_cycle_content_loss += auxiliary_cycle_content_loss.item()
                mean_auxiliary_cycle_style_loss += auxiliary_cycle_style_loss.item()
                mean_auxiliary_style_contrastive_loss += auxiliary_style_contrastive_loss.item()
                mean_weighted_auxiliary_style_contrastive_loss += (
                    contrastive_coef_for_step
                    * auxiliary_style_contrastive_loss.item()
                )
                mean_effective_style_contrastive_coef += contrastive_coef_for_step
                mean_auxiliary_motion_residual_contrastive_loss += (
                    auxiliary_motion_residual_contrastive_loss.item()
                )
                mean_weighted_motion_contrastive_loss += motion_coef_for_step * auxiliary_motion_residual_contrastive_loss.item()
                mean_effective_motion_contrastive_coef += motion_coef_for_step
                mean_auxiliary_style_norm_loss += auxiliary_style_norm_loss.item()
                for name, value in style_auxiliary_stats.items():
                    if name in maximum_stat_names:
                        mean_style_auxiliary_stats[name] = max(
                            mean_style_auxiliary_stats[name], value.item()
                        )
                        continue
                    mean_style_auxiliary_stats[name] += value.item()
                mean_auxiliary_total_loss += auxiliary_total_loss.item()
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_bc_loss /= num_updates
        mean_bounds_loss /= num_updates
        mean_auxiliary_action_reconstruction_loss /= num_updates
        mean_auxiliary_recon_loss /= num_updates
        mean_auxiliary_cycle_content_loss /= num_updates
        mean_auxiliary_cycle_style_loss /= num_updates
        mean_auxiliary_style_contrastive_loss /= num_updates
        mean_weighted_auxiliary_style_contrastive_loss /= num_updates
        mean_effective_style_contrastive_coef /= num_updates
        mean_auxiliary_motion_residual_contrastive_loss /= num_updates
        mean_weighted_motion_contrastive_loss /= num_updates
        mean_effective_motion_contrastive_coef /= num_updates
        mean_auxiliary_style_norm_loss /= num_updates
        mean_style_auxiliary_stats = {
            name: (
                (0.0 if value == -float("inf") else value)
                if name in maximum_stat_names
                else value / num_updates
            )
            for name, value in mean_style_auxiliary_stats.items()
        }
        mean_auxiliary_total_loss /= num_updates
        if mean_latent_discriminator_stats:
            self.last_latent_discriminator_stats = {
                name: value / latent_discriminator_stat_counts[name]
                for name, value in mean_latent_discriminator_stats.items()
            }
            self.last_latent_discriminator_stats.update({
                "G_effective_coef": latent_adversarial_coef,
                "G_weighted_group_balanced_bce": latent_adversarial_coef
                * self.last_latent_discriminator_stats["G_group_balanced_bce"],
                "G_weighted_all_head_bce": latent_adversarial_coef
                * self.last_latent_discriminator_stats["G_all_head_bce"],
                "stage2_iteration": float(latent_stage2_iteration),
                "D_update_fraction": num_latent_discriminator_updates / num_updates,
                "warmup_active": float(
                    latent_stage2_iteration < self.latent_discriminator_warmup_steps
                ),
            })
        if self.use_latent_discriminator:
            self._latent_stage2_iteration += 1
        if use_style_auxiliary_losses:
            self.last_auxiliary_loss_stats = {
                "action_reconstruction": mean_auxiliary_action_reconstruction_loss,
                "weighted_action_reconstruction": self.auxiliary_action_reconstruction_loss_coef * mean_auxiliary_action_reconstruction_loss,
                "recon": mean_auxiliary_recon_loss,
                "weighted_recon": self.auxiliary_recon_loss_coef * mean_auxiliary_recon_loss,
                "cycle_content": mean_auxiliary_cycle_content_loss,
                "weighted_cycle_content": self.auxiliary_cycle_content_loss_coef * mean_auxiliary_cycle_content_loss,
                "cycle_style": mean_auxiliary_cycle_style_loss,
                "weighted_cycle_style": self.auxiliary_cycle_style_loss_coef * mean_auxiliary_cycle_style_loss,
                "style_contrastive": mean_auxiliary_style_contrastive_loss,
                "weighted_style_contrastive": mean_weighted_auxiliary_style_contrastive_loss,
                "style_contrastive_effective_coef": mean_effective_style_contrastive_coef,
                "style_contrastive_plateau_active": float(
                    self._style_contrastive_plateau_active
                ),
                "motion_residual_contrastive": (
                    mean_auxiliary_motion_residual_contrastive_loss
                ),
                "weighted_motion_residual_contrastive": (
                    mean_weighted_motion_contrastive_loss
                ),
                "motion_contrastive_effective_coef": mean_effective_motion_contrastive_coef,
                "motion_contrastive_plateau_active": float(self._motion_contrastive_plateau_active),
                "style_norm_anchor": mean_auxiliary_style_norm_loss,
                "weighted_style_norm_anchor": self.auxiliary_style_norm_loss_coef * mean_auxiliary_style_norm_loss,
                **mean_style_auxiliary_stats,
                "total": mean_auxiliary_total_loss,
            }
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss, mean_bc_loss, mean_bounds_loss
    
    def load_policy_to_clone(self, file_path):
        """ Load the policy to clone (for Dagger) from a file path.

        Args:
            file_path (str): The path to the file containing the policy to clone.

        Basically, policy to clone is expected to be a jitted model.
        If we give it a regular model, we need to jit it first.
        For a jitted checkpoint, we only accept the direct path to the checkpoint file.
        For a regular checkpoint, we accept the log directory, and will automatically load the latest checkpoint (or else a path to a specific checkpoint).
        """
        num_attempts = 5
        print(f'Loading policy for BC from {file_path}...')
        for attempt in range(num_attempts):
            try:
                # basically, policy to clone is expected to be a jitted model.
                # if we give it a regular model, we need to jit it first.
                # is_jit, policy = try_load_jit_model(file_path)
                # if is_jit:
                #     policy = policy.to(self.device)
                # else:
                #     if not os.path.isfile(file_path):
                #         from rsl_rl.utils.utils import get_checkpoint_path
                #         file_path = get_checkpoint_path(file_path)
                #     loaded_dict = torch.load(file_path)
                #     policy = ActorCritic(
                #         self.actor_critic.env_obs_shapes,
                #         self.actor_critic.env_num_actions,
                #         **loaded_dict['policy_cfg']
                #     )
                #     from rsl_rl.utils.jit import get_torchscript_model
                #     policy.load_state_dict(loaded_dict['model_state_dict'])
                #     policy = get_torchscript_model(policy).to(self.device)

                if not os.path.isfile(file_path):
                    from rsl_rl.utils.utils import get_checkpoint_path
                    file_path = get_checkpoint_path(file_path, multi_gpu=self.multi_gpu, multi_gpu_rank=self.multi_gpu_rank)
                loaded_dict = torch.load(file_path)
                policy = ActorCritic(
                    self.actor_critic.env_obs_shapes,
                    self.actor_critic.env_num_actions,
                    **loaded_dict['policy_cfg']
                ).to(self.device)
                policy.load_state_dict(loaded_dict['model_state_dict'])
                print(f'Successfully loaded policy for BC from {file_path}!')
                return policy
            except Exception as exc:
                print(f'Exception {exc} when trying to load policy for BC from {file_path}...')
                wait_sec = 2 ** attempt
                print(f'Waiting {wait_sec} before trying again...')
                import time
                time.sleep(wait_sec)

    def load_teachers(self, teacher_checkpoints):
        self.teacher_checkpoints = teacher_checkpoints
        self.bc_policies = []
        for teacher_checkpoint in teacher_checkpoints:
            cheeckpoint_joined = os.path.join('logs/g1_deepmimic', teacher_checkpoint)
            self.bc_policies.append(self.load_policy_to_clone(cheeckpoint_joined))
    
    def get_teacher_actions(self, obs):
        if self.use_multi_teacher:
            selected_policy_index = obs[self.multi_teacher_select_obs_var]
            actions = torch.zeros(obs[self.multi_teacher_select_obs_var].shape[0], self.actor_critic.env_num_actions, device=self.device)
            for i in range(len(self.bc_policies)):
                actions[selected_policy_index == i] = self.bc_policies[i].act({k: v[selected_policy_index == i] for k, v in obs.items()})
            return actions
        else:
            return self.bc_policy.act(obs)
        
    def get_teacher_std(self, obs):
        if self.use_multi_teacher:
            selected_policy_index = obs[self.multi_teacher_select_obs_var]
            stds = torch.zeros(obs[self.multi_teacher_select_obs_var].shape[0], self.actor_critic.env_num_actions, device=self.device)
            for i in range(len(self.bc_policies)):
                stds[selected_policy_index == i] = self.bc_policies[i].std.detach()
            return stds
        else:
            return self.bc_policy.std.detach()
    
    def reset_teacher(self, dones):
        if self.bc_policy_loaded:
            if self.use_multi_teacher:
                for i in range(len(self.bc_policies)):
                    self.bc_policies[i].reset(dones)
            else:
                self.bc_policy.reset(dones)
