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

import numpy as np
import os
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from torch.nn.modules import rnn
from typing import Dict, List, Optional, Tuple


class EmbedMLP(nn.Module):

    def __init__(self, input_size, output_size, bias=True):
        super(EmbedMLP, self).__init__()
        self.input_proc = nn.Linear(input_size, output_size, bias=bias)
    
    def forward(self, x):
        return self.input_proc(x)

class EmbedMLPWithAttention(nn.Module):
    def __init__(self, input_size, output_size):
        super(EmbedMLPWithAttention, self).__init__()
        self.attention = nn.Parameter(torch.zeros(output_size,))
        if isinstance(input_size, tuple):
            assert len(input_size) == 1, f"Can only embed 1d observation, but obs {input_size} has shape {input_size}"
            input_size = input_size[0]
        self.embed = EmbedMLP(input_size, output_size)

    def forward(self, x):
        out = self.embed(x)
        return out * self.attention

class FlattenThenEmbedMLP(nn.Module):
    def __init__(self, input_size, output_size, bias=True):
        super(FlattenThenEmbedMLP, self).__init__()
        self.flatten = nn.Flatten()
        # embed size is product of input size
        input_size_flattened = int(np.prod(input_size))
        self.embed = EmbedMLP(input_size_flattened, output_size, bias=bias)

    def forward(self, x):
        flattened = self.flatten(x)
        return self.embed(flattened)

class FlattenThenEmbedMLPWithAttention(nn.Module):
    def __init__(self, input_size, output_size):
        super(FlattenThenEmbedMLPWithAttention, self).__init__()
        self.attention = nn.Parameter(torch.zeros(output_size,))
        self.embed = FlattenThenEmbedMLP(input_size, output_size)

    def forward(self, x):
        out = self.embed(x)
        return out * self.attention

obs_proc_types = {
    "identity": nn.Identity,
    "flatten": nn.Flatten,
    "embed": EmbedMLP,
    'flatten_then_embed': FlattenThenEmbedMLP,
    'flatten_then_embed_with_attention': FlattenThenEmbedMLPWithAttention,
    'flatten_then_embed_with_attention_to_hidden': FlattenThenEmbedMLPWithAttention,
    'embed_with_attention_to_hidden': EmbedMLPWithAttention,
}

class AdaIN(nn.Module):
    def __init__(self, style_dim, num_features):
        super().__init__()
        self.norm = nn.LayerNorm(num_features, elementwise_affine=False)
        self.fc = nn.Linear(style_dim, num_features * 2)

    def forward(self, x, s):
        # x: (B, C)  s: (B, S)
        h = self.fc(s)
        gamma, beta = torch.chunk(h, 2, dim=1)
        out = self.norm(x)
        return (1 + gamma) * out + beta


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, q_in, k_in, v_in, mask=None):
        # q_in, k_in, v_in: (B, N, C)
        B, N, C = q_in.shape
        def reshape(x):
            return x.view(B, N, self.num_heads, C // self.num_heads).permute(0,2,1,3)

        q = reshape(self.q(q_in))
        k = reshape(self.k(k_in))
        v = reshape(self.v(v_in))

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.permute(0,2,1,3).contiguous().view(B, N, C)
        out = self.proj(out)
        return out


class TransformerModulator(nn.Module):
    def __init__(self, dim, num_heads=4, num_parts=6):
        super().__init__()
        self.cross_attn = CrossAttention(dim, num_heads=num_heads)
        self.linear = nn.Linear(dim * num_parts, dim * num_parts)
        self.ff = nn.Sequential(nn.LayerNorm(dim * num_parts), nn.Linear(dim * num_parts, dim * num_parts), nn.GELU(), nn.Linear(dim * num_parts, dim * num_parts))

    def forward(self, query_feat, key_feat, value_feat):
        # query/key/value: (B, P, C)
        attended = self.cross_attn(query_feat, key_feat, value_feat)
        attended = attended.view(attended.size(0), -1)
        value_flat = value_feat.view(value_feat.size(0), -1)
        out = self.linear(value_flat) + attended
        out = out + self.ff(out)
        return out


class TransformerDecoder(nn.Module):
    def __init__(self, dim, num_heads=4, num_layers=2, num_parts=6):
        super().__init__()
        self.num_parts = num_parts
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        style_vec_dim = dim * num_parts
        self.adain = AdaIN(style_vec_dim, style_vec_dim)

    def forward(self, target_tokens, memory_tokens, style_signal: Optional[torch.Tensor] = None):
        # target_tokens: (B, P, C)
        # memory_tokens: (B, P, C)
        if style_signal is not None and self.adain is not None:
            B, P, C = target_tokens.shape
            flat = target_tokens.reshape(B, -1)  # (B, P*C)
            flat = self.adain(flat, style_signal)
            target_tokens = flat.reshape(B, P, C)
        return self.decoder(target_tokens, memory_tokens)


class StyleTransformer(nn.Module):
    """A compact Style-like backbone that embeds input into body-part tokens,
    applies encoder blocks + a PSM-style modulator + a TransformerDecoder, and
    returns a flattened feature vector of same dim as input.

    When both cnt and sty are provided, the two streams are embedded and encoded
    separately before modulation, matching the content/style split used in
    class.py.
    """
    def __init__(
        self,
        input_dim,
        num_parts=6,
        part_dim=None,
        num_enc_layers=2,
        num_dec_layers=3,
        num_heads=4,
        style_decoder_gate_init=0.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_parts = num_parts
        part_dim = max(part_dim or max(16, input_dim // max(1, num_parts)), num_heads)
        part_dim = ((part_dim + num_heads - 1) // num_heads) * num_heads
        self.part_dim = part_dim

        # project input to per-part embeddings
        self.part_proj = nn.ModuleList([nn.Linear(input_dim, part_dim) for _ in range(num_parts)])

        # small transformer encoder applied per-part sequence (we'll use a shared nn.TransformerEncoderLayer)
        encoder_layer = nn.TransformerEncoderLayer(d_model=part_dim, nhead=num_heads, dim_feedforward=part_dim*4, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_enc_layers)

        # last-block encoder (encoder_IN) similar to class.py's final IN-enabled block
        self.encoder_IN = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # decoder query and motion decoder used to generate the style-transferred motion tokens
        self.decoder_query = nn.Parameter(torch.randn(num_parts, part_dim))
        self.decoder = TransformerDecoder(part_dim, num_heads=num_heads, num_layers=num_dec_layers, num_parts=num_parts)
        self.content_decoder_gate = nn.Parameter(torch.tensor(0.0))
        self.style_decoder_gate = nn.Parameter(torch.tensor(float(style_decoder_gate_init)))

        # learnable style tokens, one token per body part, matching class.py
        self.learnable_style_token = nn.Parameter(torch.randn(1, num_parts, part_dim))

        # PSM-like modulator
        self.modulator = TransformerModulator(part_dim, num_heads=num_heads, num_parts=num_parts)

        # project decoded motion tokens back into the feature space used by policy heads
        self.motion_proj = nn.Linear(part_dim * num_parts, input_dim)

        # final proj
        self.out_proj = nn.Linear(input_dim, input_dim)
        self._generated_feature_contrib_sum = None
        self._generated_feature_share_sum = None
        self._generated_feature_contrib_count = 0
        self.record_generated_feature_contribution = True

    def _record_generated_feature_contribution(self, weighted_content_feature, weighted_generated_feature, output):
        if not self.record_generated_feature_contribution:
            return
        with torch.no_grad():
            generated_norm = weighted_generated_feature.norm(p=2, dim=-1)
            content_norm = weighted_content_feature.norm(p=2, dim=-1)
            contribution = (generated_norm / output.norm(p=2, dim=-1).clamp_min(1e-8)).mean().detach()
            mixture_share = (generated_norm / (generated_norm + content_norm).clamp_min(1e-8)).mean().detach()
            if self._generated_feature_contrib_sum is None:
                self._generated_feature_contrib_sum = contribution
                self._generated_feature_share_sum = mixture_share
            else:
                self._generated_feature_contrib_sum = self._generated_feature_contrib_sum + contribution
                self._generated_feature_share_sum = self._generated_feature_share_sum + mixture_share
            self._generated_feature_contrib_count += 1

    def get_and_reset_generated_feature_contribution(self):
        if self._generated_feature_contrib_count == 0 or self._generated_feature_contrib_sum is None:
            return None
        contribution = self._generated_feature_contrib_sum / self._generated_feature_contrib_count
        mixture_share = self._generated_feature_share_sum / self._generated_feature_contrib_count
        stats = {
            "contribution_ratio": float(contribution.item()),
            "mixture_share": float(mixture_share.item()),
            "num_forwards": int(self._generated_feature_contrib_count),
        }
        self._generated_feature_contrib_sum = None
        self._generated_feature_share_sum = None
        self._generated_feature_contrib_count = 0
        return stats

    def generate_motion(self, cnt, sty: Optional[torch.Tensor] = None, content_only: bool = False):
        # cnt/sty: (B, input_dim)
        B = cnt.shape[0]

        def encode_stream(x: torch.Tensor, add_style_token: bool = False):
            parts = [proj(x).unsqueeze(1) for proj in self.part_proj]
            parts = torch.cat(parts, dim=1)
            if add_style_token:
                style_tokens = self.learnable_style_token.expand(B, -1, -1)
                parts = torch.cat([style_tokens, parts], dim=1)
            enc = self.encoder(parts)
            return enc

        style_token_count = self.num_parts

        def decode_tokens(memory_tokens: torch.Tensor, style_signal: torch.Tensor):
            decoder_query = self.decoder_query.unsqueeze(0).expand(B, -1, -1)
            return self.decoder(decoder_query, memory_tokens, style_signal=style_signal)

        cnt_enc = encode_stream(cnt, add_style_token=True)
        cnt_of_content_motion = cnt_enc[:, style_token_count:, :]
        cnt_enc_IN = self.encoder_IN(cnt_of_content_motion)

        if content_only or sty is None:
            content_style_signal = cnt_enc_IN.reshape(B, -1)
            generated_tokens = decode_tokens(cnt_enc_IN, content_style_signal)
            return self.motion_proj(generated_tokens.reshape(B, -1))

        sty_enc_IN = encode_stream(sty, add_style_token=True)
        sty_of_sty_enc = sty_enc_IN[:, :style_token_count, :]
        cnt_of_style_motion = sty_enc_IN[:, style_token_count:, :]
        sty_enc_IN = self.encoder_IN(cnt_of_style_motion)

        # style-conditioned token refinement
        modulated = self.modulator(cnt_enc_IN, sty_enc_IN, sty_of_sty_enc)
        modulated_tokens = modulated.view(B, self.num_parts, self.part_dim)

        # TransformerDecoder generates the motion tokens that will be tracked later
        generated_tokens = decode_tokens(cnt_enc_IN + modulated_tokens, modulated)
        return self.motion_proj(generated_tokens.reshape(B, -1))

    def generate_feature(
        self,
        cnt,
        sty: Optional[torch.Tensor] = None,
        content_only: bool = False,
        record_contribution: bool = True,
    ):
        generated_motion = self.generate_motion(cnt, sty=sty, content_only=content_only)

        if content_only:
            generated_feature = self.out_proj(generated_motion)
            gate = torch.sigmoid(self.content_decoder_gate)
            output = (1 - gate) * cnt + gate * generated_feature
            if record_contribution:
                self._record_generated_feature_contribution((1 - gate) * cnt, gate * generated_feature, output)
            return output

        styled = self.out_proj(generated_motion)
        gate = torch.sigmoid(self.style_decoder_gate)
        output = (1 - gate) * cnt + gate * styled
        if record_contribution:
            self._record_generated_feature_contribution((1 - gate) * cnt, gate * styled, output)
        return output

    def forward(self, cnt, sty: Optional[torch.Tensor] = None, content_only: bool = False):
        return self.generate_feature(cnt, sty=sty, content_only=content_only)


class ForwardProcDict(nn.Module):

    def __init__(self, obs_shapes, obs_proc_spec, add_outputs=True, learn_weights=False, embed_dim=512, first_hidden_dim=256):

        super(ForwardProcDict, self).__init__()

        self.add_outputs = add_outputs
        self.learn_weights = learn_weights
        self.obs_proc_spec = obs_proc_spec
        self.first_hidden_dim = first_hidden_dim

        missing_obs_keys = [k for k in obs_proc_spec.keys() if k not in obs_shapes]
        if len(missing_obs_keys) > 0:
            print(f"ForwardProcDict ignoring obs keys missing from obs_shapes: {missing_obs_keys}")

        obs_proc_heads = {}
        extra_proj_heads = {}
        for k, v in obs_proc_spec.items():
            if k not in obs_shapes:
                continue
            if v["type"] in ["identity", "flatten",]:
                obs_proc_heads[k] = obs_proc_types[v["type"]]()
            # these project to the network input space and then add it on to the input
            elif v["type"] == "embed" or v["type"] == "flatten_then_embed" or v["type"] == "flatten_then_embed_with_attention":
                if v["type"] == "embed":
                    assert len(obs_shapes[k]) == 1, f"Can only embed 1d observation, but obs {k} has shape {obs_shapes[k]}"
                output_dim = v["output_dim"]
                obs_proc_heads[k] = obs_proc_types[v["type"]](obs_shapes[k], output_dim)
            elif v["type"] == "flatten_then_embed_with_attention_to_hidden" or v["type"] == "embed_with_attention_to_hidden":
                try:
                    extra_proj_heads[k] = obs_proc_types[v["type"]](obs_shapes[k], first_hidden_dim)
                except Exception as e:
                    print(f"Error creating extra proj head for {k}: {e}")
                    import pdb; pdb.set_trace()
            else:
                raise NotImplementedError(f"Obs proc type {v['type']} not implemented")

        self.heads = nn.ModuleDict(obs_proc_heads)
        self.extra_proj_heads = nn.ModuleDict(extra_proj_heads)

        output_shape = self.forward({k: torch.zeros(1, *obs_shapes[k]) for k in obs_shapes})[0].shape
        assert len(output_shape) == 2 # expect one batch dim and then latent dim
        self.output_shape = output_shape[1]
    
    def forward(self, input_dict: Dict[str, torch.Tensor]):
        outputs = []
        extra_add_outputs = []
        extra_proj_outputs = []
        for k, head in self.heads.items():
            head_output = head(input_dict[k])
            outputs.append(head_output)

        # extra proj heads, returned separately to be added later to the net
        for k, head in self.extra_proj_heads.items():
            head_output = head(input_dict[k])
            extra_proj_outputs.append(head_output)

        if self.add_outputs:
            ret = torch.stack(outputs, dim=0).sum(dim=0)
            if len(extra_add_outputs) > 0:
                ret = ret + torch.stack(extra_add_outputs, dim=0).sum(dim=0)
        else:
            ret = torch.cat(outputs, dim=-1)
            if len(extra_add_outputs) > 0:
                ret = ret + torch.stack(extra_add_outputs, dim=0).sum(dim=0)
        return ret, extra_proj_outputs


class SequentialWithExtraProj(nn.Sequential):

    def __init__(self, *args, **kwargs):
        super(SequentialWithExtraProj, self).__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor, extra_proj_outputs: Optional[List[torch.Tensor]] = None):
        for idx, module in enumerate(self):
            if idx == 0:
                x = module(x)
                if extra_proj_outputs is not None and len(extra_proj_outputs) > 0:
                    for extra_proj_output in extra_proj_outputs:
                        x = x + extra_proj_output
            else:
                x = module(x)
        return x


def _split_prefixed_mapping(mapping: Dict[str, object], prefix: str):
    return {k: v for k, v in mapping.items() if k.startswith(prefix)}


def _split_obs_streams(obs_shapes: Dict[str, Tuple[int, ...]], obs_proc_spec: Dict[str, Dict], prefixes=("content_", "style_")):
    shared_shapes = {k: v for k, v in obs_shapes.items() if not any(k.startswith(prefix) for prefix in prefixes)}
    shared_spec = {k: v for k, v in obs_proc_spec.items() if not any(k.startswith(prefix) for prefix in prefixes)}

    stream_shapes = {}
    stream_spec = {}
    for prefix in prefixes:
        prefix_shapes = {k: v for k, v in obs_shapes.items() if k.startswith(prefix) and k in obs_proc_spec}
        prefix_spec = {k: v for k, v in obs_proc_spec.items() if k.startswith(prefix)}
        stream_shapes[prefix] = prefix_shapes
        stream_spec[prefix] = prefix_spec

    return shared_shapes, shared_spec, stream_shapes, stream_spec

class ActorCritic(nn.Module):
    is_recurrent = False
    def __init__(self,  obs_shapes,
                        num_actions,
                        obs_proc_actor,
                        obs_proc_critic,
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        activation='elu',
                        init_noise_std=1.0,
                        lstm_dim=0,
                        layer_norm=False,
                        # StyleBackbone options
                        stage=1,
                        freeze_style_branch=False,
                        style_lr_scale=0.1,
                        content_lr_scale=0.2,
                        head_lr_scale=1.0,
                        base_lr_scale=1.0,
                        style_lr_warmup_steps=5000,
                        style_num_parts=6,
                        style_part_dim=None,
                        style_num_enc_layers=2,
                        style_num_dec_layers=3,
                        style_num_heads=4,
                        re_init_style_decoder_gate=False,
                        style_decoder_gate_init=0.0,
                        **kwargs):
        if kwargs:
            print("ActorCritic.__init__ got unexpected arguments, which will be ignored: " + str([key for key in kwargs.keys()]))
        super(ActorCritic, self).__init__()

        activation_name = activation

        # For activation monitoring
        self.activation_hooks = []
        self.activation_values = {}

        self.env_obs_shapes = obs_shapes
        self.env_num_actions = num_actions
        self.stage = stage
        self._freeze_style_branch_override = bool(freeze_style_branch)
        self.freeze_style_branch = bool(freeze_style_branch)
        self.use_style_stream = not self.freeze_style_branch
        self.style_lr_scale = float(style_lr_scale)
        self.content_lr_scale = float(content_lr_scale)
        self.head_lr_scale = float(head_lr_scale)
        self.base_lr_scale = float(base_lr_scale)
        self.style_lr_warmup_steps = int(style_lr_warmup_steps)
        self.style_decoder_gate_init = float(style_decoder_gate_init)

        actor_shared_shapes, actor_shared_spec, actor_stream_shapes, actor_stream_spec = _split_obs_streams(obs_shapes, obs_proc_actor)
        critic_shared_shapes, critic_shared_spec, critic_stream_shapes, critic_stream_spec = _split_obs_streams(obs_shapes, obs_proc_critic)

        self.actor_stream_modules = nn.ModuleDict()
        self.critic_stream_modules = nn.ModuleDict()

        def _make_backbone(input_dim):
            if input_dim <= 0:
                return None
            return StyleTransformer(
                input_dim,
                num_parts=style_num_parts,
                part_dim=style_part_dim,
                num_enc_layers=style_num_enc_layers,
                num_dec_layers=style_num_dec_layers,
                num_heads=style_num_heads,
                style_decoder_gate_init=self.style_decoder_gate_init,
            )

        def _build_stream_module(prefix, shared_shapes, shared_spec, stream_shapes, stream_spec, hidden_dim):
            modules = nn.ModuleDict()
            stream_dims = {}

            if len(shared_spec) > 0:
                input_net = ForwardProcDict(shared_shapes, shared_spec, add_outputs=False, embed_dim=256 if lstm_dim == 0 else lstm_dim, first_hidden_dim=hidden_dim)
                modules[f"{prefix}shared_input_net"] = input_net
                modules[f"{prefix}shared_backbone"] = _make_backbone(input_net.output_shape + lstm_dim)
                if len(input_net.extra_proj_heads) > 0:
                    modules[f"{prefix}shared_extra_adapter"] = nn.Linear(input_net.first_hidden_dim, input_net.output_shape + lstm_dim)
                stream_dims["shared"] = input_net.output_shape + lstm_dim

            for stream_name in ("content_", "style_"):
                if len(stream_spec[stream_name]) == 0:
                    continue
                input_net = ForwardProcDict(stream_shapes[stream_name], stream_spec[stream_name], add_outputs=False, embed_dim=256 if lstm_dim == 0 else lstm_dim, first_hidden_dim=hidden_dim)
                modules[f"{prefix}{stream_name}input_net"] = input_net
                modules[f"{prefix}{stream_name}backbone"] = _make_backbone(input_net.output_shape + lstm_dim)
                if len(input_net.extra_proj_heads) > 0:
                    modules[f"{prefix}{stream_name}extra_adapter"] = nn.Linear(input_net.first_hidden_dim, input_net.output_shape + lstm_dim)
                stream_dims[stream_name] = input_net.output_shape + lstm_dim
            return modules, stream_dims

        self.actor_stream_modules, self.actor_stream_dims = _build_stream_module("actor_", actor_shared_shapes, actor_shared_spec, actor_stream_shapes, actor_stream_spec, actor_hidden_dims[0])
        self.critic_stream_modules, self.critic_stream_dims = _build_stream_module("critic_", critic_shared_shapes, critic_shared_spec, critic_stream_shapes, critic_stream_spec, critic_hidden_dims[0])

        actor_style_dim = self.actor_stream_dims.get("style_")
        critic_style_dim = self.critic_stream_dims.get("style_")
        self.actor_stream_fallback = nn.Parameter(torch.zeros(actor_style_dim)) if actor_style_dim is not None else None
        self.critic_stream_fallback = nn.Parameter(torch.zeros(critic_style_dim)) if critic_style_dim is not None else None

        # Keep the MLP input width fixed to the full stream layout. When the
        # style stream is unavailable or disabled, feed a zero placeholder so
        # the policy head always sees the same concatenated size.
        mlp_input_dim_a = sum(self.actor_stream_dims.values())
        mlp_input_dim_c = sum(self.critic_stream_dims.values())

        def _make_activation():
            return get_activation(activation_name)

        def _build_mlp(input_dim, hidden_dims, output_dim):
            layers = []
            last_dim = input_dim
            for hidden_dim in hidden_dims:
                layers.append(nn.Linear(last_dim, hidden_dim))
                if layer_norm:
                    layers.append(nn.LayerNorm(hidden_dim))
                layers.append(_make_activation())
                last_dim = hidden_dim
            layers.append(nn.Linear(last_dim, output_dim))
            return SequentialWithExtraProj(*layers)

        # Policy heads: features are produced by stream-specific StyleBackbones,
        # then decoded by configurable MLP actor/critic heads.
        self.num_actions = num_actions
        self.actor = _build_mlp(mlp_input_dim_a, actor_hidden_dims, num_actions)
        self.critic = _build_mlp(mlp_input_dim_c, critic_hidden_dims, 1)

        self._apply_stage_freeze()

        print(f"Actor network:\nInput/backbone streams: {self.actor_stream_modules}\nMLP head: {self.actor}")
        print(f"Critic network:\nInput/backbone streams: {self.critic_stream_modules}\nMLP head: {self.critic}")

        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        self._logits_debug_reported = False
        self._clip_path_mapping_cache = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False
        
        # seems that we get better performance without init
        # self.init_memory_weights(self.memory_a, 0.001, 0.)
        # self.init_memory_weights(self.memory_c, 0.001, 0.)

    def _is_generation_param_name(self, name: str) -> bool:
        style_stream_prefixes = (
            "actor_stream_modules.actor_style_",
            "critic_stream_modules.critic_style_",
        )
        generation_modules = (
            ".modulator.",
        )
        return name.startswith(style_stream_prefixes) or any(module_name in name for module_name in generation_modules)

    def _get_optimizer_group_name(self, name: str) -> str:
        if name == "std" or name.startswith(("actor.", "critic.")):
            return "head"

        style_stream_prefixes = (
            "actor_stream_modules.actor_style_",
            "critic_stream_modules.critic_style_",
        )
        style_generation_modules = (
            ".modulator.",
            ".decoder.",
            ".decoder_query",
            ".style_decoder_gate",
            ".motion_proj.",
            ".out_proj.",
            ".learnable_style_token",
        )
        if name.startswith(style_stream_prefixes) or any(module_name in name for module_name in style_generation_modules):
            return "style"

        content_input_prefixes = (
            "actor_stream_modules.actor_content_input_net",
            "critic_stream_modules.critic_content_input_net",
        )
        content_backbone_prefixes = (
            "actor_stream_modules.actor_content_backbone",
            "critic_stream_modules.critic_content_backbone",
        )
        content_encoder_modules = (
            ".part_proj.",
            ".encoder.",
            ".encoder_IN.",
        )
        if name.startswith(content_input_prefixes):
            return "content"
        if name.startswith(content_backbone_prefixes) and any(module_name in name for module_name in content_encoder_modules):
            return "content"

        return "base"

    def _apply_stage_freeze(self):
        freeze_generation = self.freeze_style_branch
        for name, param in self.named_parameters():
            if freeze_generation and self._is_generation_param_name(name):
                param.requires_grad = False
            else:
                param.requires_grad = True

    def set_stage(self, stage: int):
        self.stage = int(stage)
        self.freeze_style_branch = self._freeze_style_branch_override
        self.use_style_stream = not self.freeze_style_branch
        self._apply_stage_freeze()

    def get_style_lr_scale(self, current_learning_iteration: int) -> float:
        if self.freeze_style_branch or not self.use_style_stream:
            return 0.0
        if current_learning_iteration < self.style_lr_warmup_steps:
            return self.style_lr_scale
        return 1.0

    def get_optimizer_lr_scales(self, current_learning_iteration: int) -> Dict[str, float]:
        content_lr_scale = self.content_lr_scale if self.stage >= 2 else 1.0
        head_lr_scale = self.head_lr_scale if self.stage >= 2 else 1.0
        base_lr_scale = self.base_lr_scale if self.stage >= 2 else 1.0
        return {
            "base": base_lr_scale,
            "content": content_lr_scale,
            "style": self.get_style_lr_scale(current_learning_iteration),
            "head": head_lr_scale,
        }

    def get_and_reset_generated_feature_contribution_stats(self) -> Dict[str, Dict[str, float]]:
        stats = {}
        for module_name, module in self.named_modules():
            if not isinstance(module, StyleTransformer):
                continue
            module_stats = module.get_and_reset_generated_feature_contribution()
            if module_stats is not None:
                if not self.use_style_stream and "style_backbone" in module_name:
                    continue
                stats[module_name] = module_stats
        return stats

    def get_decoder_gate_stats(self) -> Dict[str, Dict[str, float]]:
        stats = {}
        for module_name, module in self.named_modules():
            if not isinstance(module, StyleTransformer):
                continue
            stats[module_name] = {
                "content": float(torch.sigmoid(module.content_decoder_gate.detach()).item()),
                "style": float(torch.sigmoid(module.style_decoder_gate.detach()).item()),
            }
        return stats

    def _set_generated_feature_contribution_recording(self, enabled: bool):
        previous_states = []
        for module in self.modules():
            if isinstance(module, StyleTransformer):
                previous_states.append((module, module.record_generated_feature_contribution))
                module.record_generated_feature_contribution = enabled
        return previous_states

    def _restore_generated_feature_contribution_recording(self, previous_states):
        for module, previous_state in previous_states:
            module.record_generated_feature_contribution = previous_state

    def get_optimizer_param_groups(self, base_lr: float):
        grouped_params = {
            "base": [],
            "content": [],
            "style": [],
            "head": [],
        }
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            grouped_params[self._get_optimizer_group_name(name)].append(param)

        param_groups = []
        lr_scales = self.get_optimizer_lr_scales(current_learning_iteration=0)
        for group_name in ("base", "content", "style", "head"):
            params = grouped_params[group_name]
            if len(params) > 0:
                param_groups.append({"params": params, "lr": base_lr * lr_scales[group_name], "name": group_name})
        return param_groups
    
    def re_init_std(self, init_noise_std=1.0):
        self.std.data[:] = init_noise_std 

    def re_init_style_decoder_gates(self, gate_logit=0.0):
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, StyleTransformer):
                    module.style_decoder_gate.fill_(float(gate_logit))

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]


    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def _get_first_nonfinite_env_id(self, tensor):
        if tensor is None or torch.isfinite(tensor).all():
            return None
        if tensor.ndim == 0:
            return 0
        if tensor.ndim == 1:
            bad = (~torch.isfinite(tensor)).nonzero(as_tuple=False).flatten()
        else:
            bad_mask = ~torch.isfinite(tensor).reshape(tensor.shape[0], -1).all(dim=1)
            bad = bad_mask.nonzero(as_tuple=False).flatten()
        if len(bad) == 0:
            return None
        return int(bad[0].item())

    def _load_clip_path_mapping(self):
        if self._clip_path_mapping_cache is not None:
            return self._clip_path_mapping_cache

        self._clip_path_mapping_cache = []

        try:
            from legged_gym.tensor_utils import replay_data as replay_data_module
            runtime_mapping = getattr(replay_data_module, 'LATEST_CLIP_PATHS', None)
            if isinstance(runtime_mapping, list) and len(runtime_mapping) > 0:
                self._clip_path_mapping_cache = [str(x) for x in runtime_mapping]
                return self._clip_path_mapping_cache
        except Exception:
            pass

        raw = os.environ.get("VIDEOMIMIC_CLIP_PATHS", "").strip()
        if not raw:
            return self._clip_path_mapping_cache

        try:
            if raw.startswith("["):
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    self._clip_path_mapping_cache = [str(x) for x in parsed]
                    return self._clip_path_mapping_cache

            if os.path.isfile(raw):
                with open(raw, "r") as f:
                    content = f.read().strip()

                if not content:
                    return self._clip_path_mapping_cache

                if content.startswith("["):
                    parsed = json.loads(content)
                    if isinstance(parsed, list):
                        self._clip_path_mapping_cache = [str(x) for x in parsed]
                        return self._clip_path_mapping_cache

                self._clip_path_mapping_cache = [line.strip() for line in content.splitlines() if line.strip()]
        except Exception as e:
            print(f"Failed to parse VIDEOMIMIC_CLIP_PATHS: {e}")

        return self._clip_path_mapping_cache

    def _try_print_source_h5(self, observations, fallback_tensor=None):
        env_id = None
        if isinstance(observations, dict):
            for value in observations.values():
                env_id = self._get_first_nonfinite_env_id(value)
                if env_id is not None:
                    break
        if env_id is None:
            env_id = self._get_first_nonfinite_env_id(fallback_tensor)

        if env_id is None:
            print("source_h5: unknown (no non-finite env_id could be inferred)")
            return

        clip_idx = None
        if isinstance(observations, dict):
            for key in ["clip_index", "episode_indices", "episode_index"]:
                if key in observations:
                    value = observations[key]
                    if value.ndim == 0:
                        clip_idx = int(value.item())
                    elif value.ndim == 1 and env_id < value.shape[0]:
                        clip_idx = int(value[env_id].item())
                    elif value.ndim >= 2 and env_id < value.shape[0]:
                        clip_idx = int(value[env_id, 0].item())
                    break

        print(f"non_finite_env_id: {env_id}")
        if clip_idx is None:
            print("clip_index: unavailable in observations (add clip_index/episode_indices to obs_dict for exact h5 mapping)")
            return

        print(f"clip_index: {clip_idx}")
        mapping = self._load_clip_path_mapping()
        if 0 <= clip_idx < len(mapping):
            print(f"source_h5: {mapping[clip_idx]}")
        else:
            print("source_h5: unresolved (runtime mapping unavailable, fallback is VIDEOMIMIC_CLIP_PATHS)")

    def _encode_stream(self, stream_modules, module_prefix, stream_name, observations, apply_backbone: bool = True, style_input: Optional[torch.Tensor] = None):
        if stream_name == "":
            input_net_key = f"{module_prefix}shared_input_net"
            backbone_key = f"{module_prefix}shared_backbone"
            adapter_key = f"{module_prefix}shared_extra_adapter"
        else:
            input_net_key = f"{module_prefix}{stream_name}input_net"
            backbone_key = f"{module_prefix}{stream_name}backbone"
            adapter_key = f"{module_prefix}{stream_name}extra_adapter"

        if input_net_key not in stream_modules or backbone_key not in stream_modules:
            return None, None

        input_net = stream_modules[input_net_key]
        backbone = stream_modules[backbone_key]
        extra_adapter = stream_modules[adapter_key] if adapter_key in stream_modules else None

        stream_obs = {k: v for k, v in observations.items() if k.startswith(stream_name) or (stream_name == "" and not (k.startswith("content_") or k.startswith("style_")))}
        if len(stream_obs) == 0:
            return None, None

        processed_obs, extra_proj_outputs = input_net(stream_obs)
        if extra_proj_outputs is not None and len(extra_proj_outputs) > 0 and extra_adapter is not None:
            sum_extra = None
            for e in extra_proj_outputs:
                sum_extra = e if sum_extra is None else (sum_extra + e)
            processed_obs = processed_obs + extra_adapter(sum_extra)
        if apply_backbone and backbone is not None:
            if self.stage == 1:
                processed_obs = backbone(processed_obs, content_only=True)
            else:
                backbone_style = style_input if style_input is not None else processed_obs
                processed_obs = backbone(processed_obs, sty=backbone_style, content_only=False)
        return processed_obs, extra_proj_outputs

    def _encode_dual_stream(self, stream_modules, module_prefix, content_obs, style_obs):
        content_feat, content_extra = self._encode_stream(stream_modules, module_prefix, "content_", content_obs, apply_backbone=False)
        style_feat, style_extra = self._encode_stream(stream_modules, module_prefix, "style_", style_obs, apply_backbone=False)

        if content_feat is None and style_feat is None:
            return None, None

        if content_feat is None:
            content_feat = style_feat
        if style_feat is None:
            style_feat = content_feat

        backbone_key = f"{module_prefix}content_backbone"
        if backbone_key not in stream_modules:
            backbone_key = f"{module_prefix}style_backbone"
        backbone = stream_modules[backbone_key] if backbone_key in stream_modules else None

        if backbone is not None and self.use_style_stream:
            fused = backbone(content_feat, sty=style_feat, content_only=False)
        else:
            fused = content_feat

        extra_proj_outputs = []
        if content_extra is not None:
            extra_proj_outputs.extend(content_extra)
        if style_extra is not None:
            extra_proj_outputs.extend(style_extra)

        return fused, extra_proj_outputs

    def get_discriminator_counterfactual_observations(self, observations):
        if not self.use_style_stream:
            return {}

        content_obs = {k: v for k, v in observations.items() if k.startswith("content_")}
        style_obs = {k: v for k, v in observations.items() if k.startswith("style_")}
        if len(content_obs) == 0 or len(style_obs) == 0:
            return {}

        content_feat, _ = self._encode_stream(
            self.actor_stream_modules,
            "actor_",
            "content_",
            content_obs,
            apply_backbone=False,
        )
        style_feat, _ = self._encode_stream(
            self.actor_stream_modules,
            "actor_",
            "style_",
            style_obs,
            apply_backbone=False,
        )
        if content_feat is None or style_feat is None:
            return {}

        backbone_key = "actor_content_backbone"
        if backbone_key not in self.actor_stream_modules:
            backbone_key = "actor_style_backbone"
        if backbone_key not in self.actor_stream_modules:
            return {}

        backbone = self.actor_stream_modules[backbone_key]
        if not isinstance(backbone, StyleTransformer):
            return {}

        generated_token_motion = backbone.generate_feature(
            content_feat, sty=style_feat, content_only=False, record_contribution=False
        )
        reconstruction_motion = backbone.generate_feature(
            content_feat, sty=content_feat, content_only=False, record_contribution=False
        )
        cycle_content_motion = backbone.generate_feature(
            generated_token_motion, sty=content_feat, content_only=False, record_contribution=False
        )
        cycle_style_motion = backbone.generate_feature(
            style_feat, sty=generated_token_motion, content_only=False, record_contribution=False
        )

        return {
            "content_token_motion": content_feat.detach(),
            "style_token_motion": style_feat.detach(),
            "generated_token_motion": generated_token_motion.detach(),
            "reconstruction_motion": reconstruction_motion.detach(),
            "cycle_content_motion": cycle_content_motion.detach(),
            "cycle_style_motion": cycle_style_motion.detach(),
        }

    @staticmethod
    def _select_same_style_reference_indices(style_labels, style_content_ids):
        """Randomly pair each sample with the same style and different content."""
        labels = style_labels.long().reshape(-1)
        content_ids = style_content_ids.long().reshape(-1)
        if labels.shape != content_ids.shape:
            raise ValueError(
                "style_labels and style_content_ids must have the same shape"
            )
        batch_size = labels.shape[0]
        pair_indices = torch.arange(batch_size, device=labels.device)
        valid_pairs = torch.zeros(batch_size, dtype=torch.bool, device=labels.device)
        valid_metadata = (labels >= 0) & (content_ids >= 0)
        unique_labels = torch.unique(labels[valid_metadata])

        for label in unique_labels.tolist():
            group = torch.nonzero(
                valid_metadata & (labels == label), as_tuple=False
            ).flatten()
            group_content_ids = content_ids[group]
            for content_id in torch.unique(group_content_ids).tolist():
                sources = group[group_content_ids == content_id]
                candidates = group[group_content_ids != content_id]
                if candidates.numel() == 0:
                    continue
                sampled = torch.randint(
                    candidates.numel(),
                    (sources.numel(),),
                    device=labels.device,
                )
                pair_indices[sources] = candidates[sampled]
                valid_pairs[sources] = True
        return pair_indices, valid_pairs

    @staticmethod
    def _select_different_style_reference_indices(style_labels, style_content_ids=None):
        """Pair with a different style, preferring the same reference content."""
        labels = style_labels.long().reshape(-1)
        content_ids = None
        if style_content_ids is not None:
            content_ids = style_content_ids.long().reshape(-1)
            if labels.shape != content_ids.shape:
                raise ValueError(
                    "style_labels and style_content_ids must have the same shape"
                )
        batch_size = labels.shape[0]
        pair_indices = torch.arange(batch_size, device=labels.device)
        valid_pairs = torch.zeros(batch_size, dtype=torch.bool, device=labels.device)
        valid_labels = labels >= 0
        for source_index in torch.nonzero(valid_labels, as_tuple=False).flatten().tolist():
            candidate_mask = valid_labels & (labels != labels[source_index])
            if content_ids is not None and content_ids[source_index] >= 0:
                same_content_candidates = torch.nonzero(
                    candidate_mask & (content_ids == content_ids[source_index]),
                    as_tuple=False,
                ).flatten()
            else:
                same_content_candidates = pair_indices.new_empty(0)
            candidates = (
                same_content_candidates
                if same_content_candidates.numel() > 0
                else torch.nonzero(candidate_mask, as_tuple=False).flatten()
            )
            if candidates.numel() == 0:
                continue
            sampled = torch.randint(
                candidates.numel(),
                (),
                device=labels.device,
            )
            pair_indices[source_index] = candidates[sampled]
            valid_pairs[source_index] = True
        return pair_indices, valid_pairs

    def compute_style_auxiliary_losses(
        self,
        observations,
        contrastive_temperature=0.1,
        contrastive_anchor_margin=0.2,
        contrastive_target_attraction_coef=0.0,
        contrastive_residual_norm_coef=0.0,
        reference_supcon_coef=0.0,
        motion_residual_contrastive_temperature=0.1,
        motion_residual_positive_distance_coef=0.1,
        motion_residual_target_attraction_coef=0.0,
        motion_residual_anchor_margin_coef=0.0,
        motion_residual_anchor_margin=0.2,
        motion_residual_norm_coef=0.0,
        compute_motion_residual_contrastive=False,
        motion_residual_batch_size=1024,
        action_reconstruction_teacher=None,
        compute_reconstruction=True,
        compute_cycle_content=True,
        compute_cycle_style=True,
        compute_latent_contrastive=True,
        compute_style_consistency=True,
        compute_latent_discriminator=True,
    ):
        if not self.use_style_stream:
            return {}

        content_obs = {k: v for k, v in observations.items() if k.startswith("content_")}
        style_obs = {k: v for k, v in observations.items() if k.startswith("style_")}
        if len(content_obs) == 0 or len(style_obs) == 0:
            return {}

        # Auxiliary batches also carry the canonical tensor as a separate field
        # for monitoring.  Substitute it explicitly so G's style condition and
        # its real-style anchor cannot diverge if a caller supplies a legacy
        # robot-relative ``style_deepmimic`` tensor.
        reference_style_observation = observations.get("style_reference_deepmimic")
        if (
            reference_style_observation is not None
            and "style_deepmimic" in style_obs
        ):
            style_obs = dict(style_obs)
            style_obs["style_deepmimic"] = reference_style_observation

        content_feat, _ = self._encode_stream(
            self.actor_stream_modules,
            "actor_",
            "content_",
            content_obs,
            apply_backbone=False,
        )
        style_feat, _ = self._encode_stream(
            self.actor_stream_modules,
            "actor_",
            "style_",
            style_obs,
            apply_backbone=False,
        )
        if content_feat is None or style_feat is None:
            return {}

        # G and the real-style anchor now share the same reference-only encoding.
        anchor_style_feat = style_feat

        backbone_key = "actor_content_backbone"
        if backbone_key not in self.actor_stream_modules:
            backbone_key = "actor_style_backbone"
        if backbone_key not in self.actor_stream_modules:
            return {}

        backbone = self.actor_stream_modules[backbone_key]
        if not isinstance(backbone, StyleTransformer):
            return {}

        content_target = content_feat.detach()
        style_target = style_feat.detach()
        anchor_style_target = anchor_style_feat.detach()

        reset_samples = observations.get("monitor_just_reset")
        if reset_samples is None:
            loss_valid_mask = torch.ones(
                content_target.shape[0], dtype=torch.bool, device=content_target.device
            )
        else:
            loss_valid_mask = ~reset_samples.bool().reshape(-1)
            if loss_valid_mask.shape[0] != content_target.shape[0]:
                raise ValueError(
                    "monitor_just_reset batch size does not match style features"
                )

        def masked_sample_mean(value):
            if value.ndim > 1:
                value = value.reshape(value.shape[0], -1).mean(dim=-1)
            valid = loss_valid_mask & torch.isfinite(value)
            if valid.any():
                return value[valid].mean()
            # Preserve a differentiable zero if an unusually small minibatch
            # consists entirely of reset transitions.
            return value.sum() * 0.0

        def masked_feature_mse(lhs, rhs):
            return masked_sample_mean((lhs - rhs).pow(2))

        def generate_feature(cnt, sty):
            return backbone.generate_feature(
                cnt,
                sty=sty,
                content_only=False,
                record_contribution=False,
            )

        generated_feature = generate_feature(content_target, style_target)
        reconstruction_feature = (
            generate_feature(content_target, content_target) if compute_reconstruction else None
        )
        cycle_content_feature = (
            generate_feature(generated_feature, content_target) if compute_cycle_content else None
        )
        cycle_style_feature = (
            generate_feature(style_target, generated_feature) if compute_cycle_style else None
        )
        style_consistency_loss = generated_feature.new_zeros(())
        style_contrastive_loss = generated_feature.new_zeros(())
        eps = 1e-6
        generated_residual = generated_feature - content_target
        generated_latent_rms = generated_feature.pow(2).mean(dim=-1).add(eps).sqrt()
        content_latent_rms = content_target.pow(2).mean(dim=-1).add(eps).sqrt()
        real_latent_rms = style_target.pow(2).mean(dim=-1).add(eps).sqrt()
        target_latent_rms = 0.5 * (content_latent_rms + real_latent_rms)
        latent_norm_log_ratio = torch.log(
            generated_latent_rms / target_latent_rms.detach().clamp_min(eps)
        )
        style_norm_anchor_loss = masked_sample_mean(latent_norm_log_ratio.pow(2))

        def add_latent_health_stats(stats, prefix, feature, rms):
            stats.update({
                f"{prefix}_latent_rms_p99": torch.quantile(rms.detach(), 0.99),
                f"{prefix}_latent_nonfinite_fraction": (
                    ~torch.isfinite(feature.detach())
                ).float().mean(),
            })

        consistency_stats = {
            "style_auxiliary_valid_fraction": loss_valid_mask.float().mean(),
            "style_contrastive_loss": generated_feature.new_zeros(()),
            "style_contrastive_active_fraction": generated_feature.new_zeros(()),
            "style_contrastive_pair_fraction": generated_feature.new_zeros(()),
            "style_contrastive_infonce": generated_feature.new_zeros(()),
            "style_contrastive_positive_loss": generated_feature.new_zeros(()),
            "style_contrastive_generated_anchor_loss": generated_feature.new_zeros(()),
            "style_contrastive_generated_anchor_accuracy": generated_feature.new_zeros(()),
            "style_contrastive_residual_prototype_loss": generated_feature.new_zeros(()),
            "style_contrastive_residual_prototype_accuracy": generated_feature.new_zeros(()),
            "style_contrastive_target_anchor_margin_loss": generated_feature.new_zeros(()),
            "style_contrastive_target_anchor_similarity": generated_feature.new_zeros(()),
            "style_contrastive_max_wrong_anchor_similarity": generated_feature.new_zeros(()),
            "style_contrastive_target_wrong_anchor_margin": generated_feature.new_zeros(()),
            "style_contrastive_target_anchor_attraction_loss": generated_feature.new_zeros(()),
            "style_contrastive_weighted_target_anchor_attraction_loss": generated_feature.new_zeros(()),
            "style_contrastive_residual_norm_ratio_loss": generated_feature.new_zeros(()),
            "style_contrastive_weighted_residual_norm_ratio_loss": generated_feature.new_zeros(()),
            "style_contrastive_generated_to_real_residual_norm_ratio": generated_feature.new_zeros(()),
            "style_reference_supcon_loss": generated_feature.new_zeros(()),
            "style_reference_weighted_supcon_loss": generated_feature.new_zeros(()),
            "style_reference_supcon_accuracy": generated_feature.new_zeros(()),
            "style_reference_supcon_pair_fraction": generated_feature.new_zeros(()),
            "motion_residual_contrastive_loss": generated_feature.new_zeros(()),
            "motion_residual_contrastive_infonce": generated_feature.new_zeros(()),
            "motion_residual_positive_distance": generated_feature.new_zeros(()),
            "motion_residual_contrastive_accuracy": generated_feature.new_zeros(()),
            "motion_residual_target_wrong_margin": generated_feature.new_zeros(()),
            "motion_residual_pair_fraction": generated_feature.new_zeros(()),
            "motion_residual_rms": generated_feature.new_zeros(()),
            "style_anchor_real_loo_loss": generated_feature.new_zeros(()),
            "style_anchor_real_loo_accuracy": generated_feature.new_zeros(()),
            "style_anchor_real_loo_valid_fraction": generated_feature.new_zeros(()),
            "style_anchor_reference_loo_loss": generated_feature.new_zeros(()),
            "style_anchor_reference_loo_accuracy": generated_feature.new_zeros(()),
            "style_anchor_reference_loo_valid_fraction": generated_feature.new_zeros(()),
            "style_anchor_within_class_cosine": generated_feature.new_zeros(()),
            "style_anchor_max_interclass_cosine": generated_feature.new_zeros(()),
            "style_anchor_chance_accuracy": generated_feature.new_zeros(()),
            "style_anchor_min_clips_per_class": generated_feature.new_zeros(()),
            "style_anchor_channel_scale_p50": generated_feature.new_zeros(()),
            "style_anchor_channel_scale_p99": generated_feature.new_zeros(()),
            "style_anchor_channel_scale_max": generated_feature.new_zeros(()),
            "style_anchor_reference_only_fraction": generated_feature.new_zeros(()),
            "style_positive_cosine_distance": generated_feature.new_zeros(()),
            "style_negative_cosine_distance": generated_feature.new_zeros(()),
            "feature_content_post_reset_link_position_rms_p99": generated_feature.new_zeros(()),
            "feature_content_post_reset_link_position_rms_max": generated_feature.new_zeros(()),
            "generated_to_target_latent_rms_ratio": (
                generated_latent_rms.detach() / target_latent_rms.detach().clamp_min(eps)
            ).mean(),
            "generated_residual_rms": generated_residual.detach().pow(2).mean(dim=-1).sqrt().mean(),
            "style_norm_anchor_loss": style_norm_anchor_loss.detach(),
        }
        reset_link_rms = observations.get("monitor_content_link_position_rms")
        if reset_samples is not None and reset_link_rms is not None:
            reset_link_rms = reset_link_rms.reshape(-1)
            valid_reset_links = reset_samples.bool().reshape(-1) & torch.isfinite(
                reset_link_rms
            )
            if valid_reset_links.any():
                reset_values = reset_link_rms[valid_reset_links]
                consistency_stats.update({
                    "feature_content_post_reset_link_position_rms_p99": torch.quantile(
                        reset_values, 0.99
                    ),
                    "feature_content_post_reset_link_position_rms_max": reset_values.max(),
                })
        add_latent_health_stats(
            consistency_stats, "generated", generated_feature, generated_latent_rms
        )
        add_latent_health_stats(
            consistency_stats, "content", content_target, content_latent_rms
        )
        add_latent_health_stats(
            consistency_stats, "real", style_target, real_latent_rms
        )
        style_labels = observations.get("style_label")
        style_content_ids = observations.get("style_content_id")
        motion_residual_contrastive_loss = generated_feature.new_zeros(())
        latent_real_style_residual = torch.zeros_like(style_target)
        latent_reference_center = torch.zeros_like(style_target[0])
        latent_reference_class_fraction = generated_feature.new_zeros(())
        # Both latent D and contrastive residual-norm supervision need this target.
        if (
            (compute_latent_discriminator or compute_latent_contrastive)
            and style_labels is not None
        ):
            latent_labels = style_labels.long().reshape(-1)
            valid_reference = (
                loss_valid_mask
                & (latent_labels >= 0)
                & torch.isfinite(style_target).all(dim=-1)
            )
            if valid_reference.any():
                with torch.no_grad():
                    valid_reference_labels = latent_labels[valid_reference]
                    reference_labels = torch.unique(valid_reference_labels, sorted=True)
                    reference_class_means = torch.stack([
                        style_target[valid_reference & (latent_labels == label)].mean(dim=0)
                        for label in reference_labels
                    ])
                    # Use a class-balanced neutral point so frequent labels do
                    # not shift every real style residual in the minibatch.
                    latent_reference_center = reference_class_means.mean(dim=0)
                    # Preserve each reference sample's within-class variation.
                    # Only the neutral center is class-balanced; replacing
                    # samples by their class mean creates a prototype-vs-sample
                    # shortcut unrelated to real/fake style quality.
                    latent_real_style_residual[valid_reference] = (
                        style_target[valid_reference]
                        - latent_reference_center
                    )
                    label_count = observations.get("style_label_count")
                    if label_count is None:
                        total_label_count = int(reference_labels.max().item()) + 1
                    else:
                        total_label_count = int(label_count.max().item())
                    latent_reference_class_fraction = generated_feature.new_tensor(
                        reference_labels.numel() / max(total_label_count, 1)
                    )
        if (
            (compute_latent_contrastive or compute_style_consistency)
            and style_labels is not None
            and style_content_ids is not None
            and style_target.shape[0] > 1
        ):
            loss_style_labels = style_labels.long().reshape(-1).clone()
            loss_style_content_ids = style_content_ids.long().reshape(-1).clone()
            loss_style_labels[~loss_valid_mask] = -1
            loss_style_content_ids[~loss_valid_mask] = -1
            consistency_indices, valid_consistency_pairs = self._select_same_style_reference_indices(
                loss_style_labels,
                loss_style_content_ids,
            )
            with torch.no_grad():
                generated_with_same_style = generate_feature(
                    content_target,
                    style_target[consistency_indices],
                )
            same_style_residual = generated_with_same_style - content_target
            positive_distance = 1.0 - F.cosine_similarity(
                generated_residual,
                same_style_residual,
                dim=-1,
                eps=eps,
            )
            if valid_consistency_pairs.any():
                valid_positive_distance = positive_distance[valid_consistency_pairs]
                style_consistency_loss = valid_positive_distance.mean()
                consistency_stats["style_positive_cosine_distance"] = (
                    valid_positive_distance.detach().mean()
                )
            labels = loss_style_labels
            valid_labels = (labels >= 0) & torch.isfinite(anchor_style_target).all(dim=-1)
            unique_labels = torch.unique(labels[valid_labels])
            if compute_latent_contrastive and unique_labels.numel() > 1:
                temperature = float(contrastive_temperature)
                anchor_residual = F.normalize(generated_residual, dim=-1, eps=1e-3)
                positive_residual = F.normalize(same_style_residual, dim=-1, eps=1e-3)
                positive_similarity = (anchor_residual * positive_residual).sum(dim=-1)
                positive_logits = positive_similarity / temperature

                # Every negative uses the same content as its anchor; only the style label changes.
                negative_logits = []
                negative_distances = []
                for label in unique_labels:
                    negative_mask = valid_consistency_pairs & (labels != label)
                    logits = positive_logits.new_full(positive_logits.shape, -torch.inf)
                    if negative_mask.any():
                        candidates = torch.nonzero(labels == label, as_tuple=False).flatten()
                        reference_index = candidates[torch.randint(candidates.numel(), (), device=labels.device)]
                        with torch.no_grad():
                            negative_feature = generate_feature(
                                content_target[negative_mask],
                                style_target[reference_index].expand(negative_mask.sum(), -1),
                            )
                            negative_residual = F.normalize(
                                negative_feature - content_target[negative_mask], dim=-1, eps=1e-3
                            )
                        similarity = (anchor_residual[negative_mask] * negative_residual).sum(dim=-1)
                        logits = logits.index_put((negative_mask,), similarity / temperature)
                        negative_distances.append((1.0 - similarity.detach()).mean())
                    negative_logits.append(logits)

                valid_contrastive_pairs = valid_consistency_pairs & valid_labels
                if valid_contrastive_pairs.any():
                    negatives = torch.stack(negative_logits, dim=1)[valid_contrastive_pairs]
                    positives = positive_logits[valid_contrastive_pairs]
                    residual_infonce = (
                        torch.logsumexp(torch.cat((positives.unsqueeze(1), negatives), dim=1), dim=1)
                        - positives
                    ).mean()
                    positive_loss = positive_distance[valid_contrastive_pairs].mean()
                    style_contrastive_loss = residual_infonce + positive_loss
                    consistency_stats.update({
                        "style_contrastive_infonce": residual_infonce.detach(),
                        "style_contrastive_positive_loss": positive_loss.detach(),
                        "style_contrastive_active_fraction": (
                            negatives.detach().max(dim=1).values >= positives.detach()
                        ).float().mean(),
                        "style_contrastive_pair_fraction": valid_contrastive_pairs.float().mean(),
                        "style_negative_cosine_distance": torch.stack(negative_distances).mean(),
                    })

                # Build robust real-style anchors in a shared comparison space. Channel-wise
                # robust scaling prevents a few mixed-unit observation channels from dominating;
                # sample and per-clip normalization gives every clip equal class-center weight.
                with torch.no_grad():
                    valid_real = anchor_style_target[valid_labels]
                    channel_center = valid_real.median(dim=0).values
                    centered_real = anchor_style_target - channel_center
                    centered_valid_real = centered_real[valid_labels]
                    mad_scale = centered_valid_real.abs().median(dim=0).values * 1.4826
                    rms_scale = centered_valid_real.pow(2).mean(dim=0).sqrt()
                    channel_scale = torch.where(mad_scale > 1e-3, mad_scale, rms_scale)
                    channel_scale = channel_scale.clamp_min(1e-3)
                    real_unit = F.normalize(
                        centered_real / channel_scale, dim=-1, eps=1e-3
                    )

                    style_clip_indices = observations.get("style_clip_index")
                    if style_clip_indices is None:
                        style_clip_indices = torch.arange(
                            labels.shape[0], device=labels.device
                        )
                    style_clip_indices = style_clip_indices.long().reshape(-1)

                    valid_indices = torch.nonzero(valid_labels, as_tuple=False).flatten()
                    valid_clip_ids, sample_clip_indices = torch.unique(
                        style_clip_indices[valid_labels],
                        sorted=True,
                        return_inverse=True,
                    )
                    num_valid_clips = valid_clip_ids.numel()
                    clip_sums = real_unit.new_zeros(num_valid_clips, real_unit.shape[-1])
                    clip_sums.index_add_(0, sample_clip_indices, real_unit[valid_labels])
                    clip_counts = torch.bincount(
                        sample_clip_indices, minlength=num_valid_clips
                    ).to(real_unit.dtype)
                    clip_centers = F.normalize(
                        clip_sums / clip_counts.unsqueeze(1), dim=-1, eps=1e-3
                    )

                    # A replay clip has exactly one filename-derived style label.
                    clip_label_sums = labels.new_zeros(num_valid_clips)
                    clip_label_sums.index_add_(
                        0, sample_clip_indices, labels[valid_labels]
                    )
                    clip_labels = clip_label_sums // clip_counts.long()
                    clip_class_indices = torch.searchsorted(unique_labels, clip_labels)
                    class_clip_sums = real_unit.new_zeros(
                        unique_labels.numel(), real_unit.shape[-1]
                    )
                    class_clip_sums.index_add_(0, clip_class_indices, clip_centers)
                    class_clip_counts = torch.bincount(
                        clip_class_indices, minlength=unique_labels.numel()
                    )
                    real_centers = F.normalize(class_clip_sums, dim=-1, eps=1e-3)

                    real_targets = torch.searchsorted(unique_labels, labels[valid_labels])
                    real_validation_logits = real_unit[valid_labels] @ real_centers.T / temperature
                    real_loo_valid = class_clip_counts[real_targets] > 1
                    loo_centers = F.normalize(
                        class_clip_sums[real_targets] - clip_centers[sample_clip_indices],
                        dim=-1,
                        eps=1e-3,
                    )
                    real_positive_cosine = (
                        real_unit[valid_indices] * loo_centers
                    ).sum(dim=-1)
                    valid_rows = torch.nonzero(real_loo_valid, as_tuple=False).flatten()
                    real_validation_logits[
                        valid_rows, real_targets[valid_rows]
                    ] = real_positive_cosine[valid_rows] / temperature

                # Train the online reference-only style encoder independently.
                # Center/scale and class anchors remain stop-gradient targets;
                # only style_feat and its sampled reference pairs are online.
                reference_supcon_loss = generated_feature.new_zeros(())
                reference_supcon_accuracy = generated_feature.new_zeros(())
                reference_supcon_pair_fraction = generated_feature.new_zeros(())
                valid_reference_pairs = valid_consistency_pairs & valid_labels
                # Disabled SupCon keeps zero metrics and skips reference-pair computation.
                if reference_supcon_coef != 0.0 and valid_reference_pairs.any():
                    online_reference_unit = F.normalize(
                        (style_feat - channel_center) / channel_scale,
                        dim=-1,
                        eps=1e-3,
                    )
                    reference_positive_similarity = (
                        online_reference_unit
                        * online_reference_unit[consistency_indices]
                    ).sum(dim=-1)
                    reference_positive_logits = (
                        reference_positive_similarity / temperature
                    )
                    reference_negative_logits = []
                    for label in unique_labels:
                        negative_mask = valid_reference_pairs & (labels != label)
                        logits = reference_positive_logits.new_full(
                            reference_positive_logits.shape, -torch.inf
                        )
                        if negative_mask.any():
                            candidates = torch.nonzero(
                                labels == label, as_tuple=False
                            ).flatten()
                            reference_index = candidates[
                                torch.randint(
                                    candidates.numel(), (), device=labels.device
                                )
                            ]
                            similarity = (
                                online_reference_unit[negative_mask]
                                * online_reference_unit[reference_index]
                            ).sum(dim=-1)
                            logits = logits.index_put(
                                (negative_mask,), similarity / temperature
                            )
                        reference_negative_logits.append(logits)
                    reference_negatives = torch.stack(
                        reference_negative_logits, dim=1
                    )[valid_reference_pairs]
                    reference_positives = reference_positive_logits[
                        valid_reference_pairs
                    ]
                    reference_supcon_loss = (
                        torch.logsumexp(
                            torch.cat(
                                (
                                    reference_positives.unsqueeze(1),
                                    reference_negatives,
                                ),
                                dim=1,
                            ),
                            dim=1,
                        )
                        - reference_positives
                    ).mean()
                    reference_supcon_accuracy = (
                        reference_positives.detach()
                        > reference_negatives.detach().max(dim=1).values
                    ).float().mean()
                    reference_supcon_pair_fraction = (
                        valid_reference_pairs.float().mean()
                    )

                # Classify the style delta itself.  Using the full generated
                # feature lets the content component satisfy the prototype
                # objective while the residual remains style-invariant.
                generated_residual_comparison = F.normalize(
                    generated_residual / channel_scale,
                    dim=-1,
                    eps=1e-3,
                )
                residual_prototype_logits = (
                    generated_residual_comparison[valid_labels]
                    @ real_centers.T
                    / temperature
                )
                residual_prototype_loss = F.cross_entropy(
                    residual_prototype_logits, real_targets
                )
                target_anchor_similarity = (
                    generated_residual_comparison[valid_labels]
                    * real_centers[real_targets]
                ).sum(dim=-1)
                target_anchor_mask = F.one_hot(
                    real_targets, num_classes=unique_labels.numel()
                ).bool()
                max_wrong_anchor_similarity = (
                    generated_residual_comparison[valid_labels] @ real_centers.T
                ).masked_fill(target_anchor_mask, -torch.inf).max(dim=1).values
                target_wrong_anchor_margin = (
                    target_anchor_similarity - max_wrong_anchor_similarity
                )
                target_anchor_margin_loss = F.relu(
                    float(contrastive_anchor_margin) - target_wrong_anchor_margin
                ).mean()
                target_anchor_attraction_loss = (
                    1.0 - target_anchor_similarity
                ).mean()
                generated_residual_norm = generated_residual[valid_labels].pow(2).mean(
                    dim=-1
                ).add(eps).sqrt()
                real_style_residual_norm = latent_real_style_residual[
                    valid_labels
                ].detach().pow(2).mean(dim=-1).add(eps).sqrt()
                residual_norm_log_ratio = torch.log(
                    generated_residual_norm
                    / real_style_residual_norm.clamp_min(eps)
                )
                residual_norm_ratio_loss = F.smooth_l1_loss(
                    residual_norm_log_ratio,
                    torch.zeros_like(residual_norm_log_ratio),
                )
                generated_anchor_loss = (
                    residual_prototype_loss
                    + target_anchor_margin_loss
                    + float(contrastive_target_attraction_coef)
                    * target_anchor_attraction_loss
                    + float(contrastive_residual_norm_coef)
                    * residual_norm_ratio_loss
                )
                style_contrastive_loss = (
                    style_contrastive_loss
                    + generated_anchor_loss
                    + float(reference_supcon_coef) * reference_supcon_loss
                )

                with torch.no_grad():
                    if real_loo_valid.any():
                        real_loo_loss = F.cross_entropy(
                            real_validation_logits[real_loo_valid],
                            real_targets[real_loo_valid],
                        )
                        real_loo_accuracy = (
                            real_validation_logits[real_loo_valid].argmax(dim=1)
                            == real_targets[real_loo_valid]
                        ).float().mean()
                        within_class_cosine = real_positive_cosine[real_loo_valid].mean()
                    else:
                        real_loo_loss = generated_feature.new_zeros(())
                        real_loo_accuracy = generated_feature.new_zeros(())
                        within_class_cosine = generated_feature.new_zeros(())
                    center_similarity = real_centers @ real_centers.T
                    center_similarity.fill_diagonal_(-torch.inf)
                    max_interclass_cosine = center_similarity.max()
                consistency_stats.update({
                    "style_contrastive_loss": style_contrastive_loss.detach(),
                    "style_contrastive_generated_anchor_loss": generated_anchor_loss.detach(),
                    "style_contrastive_generated_anchor_accuracy": (
                        residual_prototype_logits.detach().argmax(dim=1) == real_targets
                    ).float().mean(),
                    "style_contrastive_residual_prototype_loss": (
                        residual_prototype_loss.detach()
                    ),
                    "style_contrastive_residual_prototype_accuracy": (
                        residual_prototype_logits.detach().argmax(dim=1) == real_targets
                    ).float().mean(),
                    "style_contrastive_target_anchor_margin_loss": (
                        target_anchor_margin_loss.detach()
                    ),
                    "style_contrastive_target_anchor_similarity": (
                        target_anchor_similarity.detach().mean()
                    ),
                    "style_contrastive_max_wrong_anchor_similarity": (
                        max_wrong_anchor_similarity.detach().mean()
                    ),
                    "style_contrastive_target_wrong_anchor_margin": (
                        target_wrong_anchor_margin.detach().mean()
                    ),
                    "style_contrastive_target_anchor_attraction_loss": (
                        target_anchor_attraction_loss.detach()
                    ),
                    "style_contrastive_weighted_target_anchor_attraction_loss": (
                        float(contrastive_target_attraction_coef)
                        * target_anchor_attraction_loss.detach()
                    ),
                    "style_contrastive_residual_norm_ratio_loss": (
                        residual_norm_ratio_loss.detach()
                    ),
                    "style_contrastive_weighted_residual_norm_ratio_loss": (
                        float(contrastive_residual_norm_coef)
                        * residual_norm_ratio_loss.detach()
                    ),
                    "style_contrastive_generated_to_real_residual_norm_ratio": (
                        generated_residual_norm.detach()
                        / real_style_residual_norm
                    ).mean(),
                    "style_reference_supcon_loss": reference_supcon_loss.detach(),
                    "style_reference_weighted_supcon_loss": (
                        float(reference_supcon_coef)
                        * reference_supcon_loss.detach()
                    ),
                    "style_reference_supcon_accuracy": reference_supcon_accuracy,
                    "style_reference_supcon_pair_fraction": (
                        reference_supcon_pair_fraction
                    ),
                    "style_anchor_real_loo_loss": real_loo_loss,
                    "style_anchor_real_loo_accuracy": real_loo_accuracy,
                    "style_anchor_real_loo_valid_fraction": real_loo_valid.float().mean(),
                    "style_anchor_reference_loo_loss": real_loo_loss,
                    "style_anchor_reference_loo_accuracy": real_loo_accuracy,
                    "style_anchor_reference_loo_valid_fraction": real_loo_valid.float().mean(),
                    "style_anchor_within_class_cosine": within_class_cosine,
                    "style_anchor_max_interclass_cosine": max_interclass_cosine,
                    "style_anchor_chance_accuracy": generated_feature.new_tensor(
                        1.0 / unique_labels.numel()
                    ),
                    "style_anchor_min_clips_per_class": generated_feature.new_tensor(
                        float(class_clip_counts.min().item())
                    ),
                    "style_anchor_channel_scale_p50": torch.quantile(channel_scale, 0.5),
                    "style_anchor_channel_scale_p99": torch.quantile(channel_scale, 0.99),
                    "style_anchor_channel_scale_max": channel_scale.max(),
                    "style_anchor_reference_only_fraction": generated_feature.new_tensor(
                        float(reference_style_observation is not None)
                    ),
                })

        action_losses = {}
        if compute_motion_residual_contrastive or action_reconstruction_teacher is not None:
            action_losses = self.compute_action_auxiliary_losses(
                observations,
                batch_size=motion_residual_batch_size,
                compute_contrastive=compute_motion_residual_contrastive,
                temperature=motion_residual_contrastive_temperature,
                positive_distance_coef=motion_residual_positive_distance_coef,
                target_attraction_coef=motion_residual_target_attraction_coef,
                anchor_margin_coef=motion_residual_anchor_margin_coef,
                anchor_margin=motion_residual_anchor_margin,
                residual_norm_coef=motion_residual_norm_coef,
                teacher=action_reconstruction_teacher,
            )

        style_stat_loss = generated_feature.new_zeros(())
        if compute_cycle_style:
            if generated_feature.shape[-1] % backbone.num_parts == 0:
                generated_style = generated_feature.view(generated_feature.shape[0], backbone.num_parts, -1)
                style_feature = style_target.view(style_target.shape[0], backbone.num_parts, -1)
            else:
                generated_style = generated_feature.unsqueeze(1)
                style_feature = style_target.unsqueeze(1)

            generated_style_mean = generated_style.mean(dim=-1)
            style_mean = style_feature.mean(dim=-1)
            generated_style_std = generated_style.std(dim=-1, unbiased=False)
            style_std = style_feature.std(dim=-1, unbiased=False)
            style_stat_loss = masked_feature_mse(
                generated_style_mean, style_mean
            ) + masked_feature_mse(generated_style_std, style_std)

        return {
            "recon": masked_feature_mse(reconstruction_feature, content_target) if compute_reconstruction else generated_feature.new_zeros(()),
            "cycle_content": masked_feature_mse(cycle_content_feature, content_target) if compute_cycle_content else generated_feature.new_zeros(()),
            "cycle_style": masked_feature_mse(cycle_style_feature, style_target) + style_stat_loss if compute_cycle_style else generated_feature.new_zeros(()),
            "style_consistency": style_consistency_loss,
            "style_contrastive": style_contrastive_loss,
            "motion_residual_contrastive": motion_residual_contrastive_loss,
            "style_norm_anchor": style_norm_anchor_loss,
            "latent_generated_style_residual": generated_residual[loss_valid_mask],
            "latent_real_style_residual": latent_real_style_residual[loss_valid_mask],
            "latent_d_generated_style_residual_rms": (
                masked_sample_mean(generated_residual.detach().pow(2)).sqrt()
            ),
            "latent_d_real_style_residual_rms": (
                masked_sample_mean(
                    latent_real_style_residual.detach().pow(2)
                ).sqrt()
            ),
            "latent_d_reference_center_rms": (
                latent_reference_center.detach().pow(2).mean().sqrt()
            ),
            "latent_d_reference_class_fraction": latent_reference_class_fraction,
            "latent_style_label": (
                None
                if style_labels is None
                else style_labels.long().reshape(-1)[loss_valid_mask]
            ),
            **consistency_stats,
            **action_losses,
        }

    def _make_zero_stream_feature(self, reference_tensor: torch.Tensor, feature_dim: int, fallback_parameter: Optional[torch.Tensor] = None):
        if fallback_parameter is None:
            return reference_tensor.new_zeros(reference_tensor.shape[0], feature_dim)
        return fallback_parameter.unsqueeze(0).expand(reference_tensor.shape[0], -1)

    @staticmethod
    def _sample_style_anchors(labels, valid, batch_size):
        """Sample without replacement, giving each available style equal priority."""
        groups, priorities = [], []
        unique_labels = torch.unique(labels[valid])
        unique_labels = unique_labels[torch.randperm(unique_labels.numel(), device=labels.device)]
        for order, label in enumerate(unique_labels):
            indices = torch.nonzero(valid & (labels == label), as_tuple=False).flatten()
            indices = indices[torch.randperm(indices.numel(), device=labels.device)]
            groups.append(indices)
            priorities.append(torch.arange(indices.numel(), device=labels.device) * unique_labels.numel() + order)
        if not groups:
            return labels.new_empty(0)
        indices = torch.cat(groups)
        return indices[torch.cat(priorities).argsort()[:batch_size]]

    def compute_action_auxiliary_losses(
        self, observations, batch_size=1024, compute_contrastive=True,
        temperature=0.1, positive_distance_coef=0.1, teacher=None,
        target_attraction_coef=0.0, anchor_margin_coef=0.0,
        anchor_margin=0.2, residual_norm_coef=0.0,
    ):
        """Action identity reconstruction and residual contrast on a bounded batch.

        Anchor state/content stays fixed across all four forwards. References are
        drawn from the entire valid minibatch, not just the sampled anchors.
        The frozen teacher sees the same state/content and self-style condition.
        """
        if batch_size <= 0 or temperature <= 0:
            raise ValueError("Action auxiliary batch size and temperature must be positive")
        content = observations["content_deepmimic"]
        reference = observations.get("content_reference_deepmimic", content)
        style = observations.get("style_reference_deepmimic", observations["style_deepmimic"])
        if content.shape != reference.shape or content.shape != style.shape:
            raise ValueError("Action auxiliary content/style reference shapes must match")
        zero = content.new_zeros(())
        result = {name: zero for name in (
            "action_reconstruction", "action_reconstruction_anchor_count",
            "motion_residual_contrastive", "motion_residual_contrastive_loss",
            "motion_residual_contrastive_infonce", "motion_residual_positive_distance",
            "motion_residual_contrastive_accuracy", "motion_residual_target_wrong_margin",
            "motion_residual_pair_fraction", "motion_residual_rms",
            "motion_residual_anchor_count",
        )}
        n = content.shape[0]
        valid = ~observations.get("monitor_just_reset", torch.zeros(n, device=content.device, dtype=torch.bool)).bool().reshape(-1)
        labels = observations.get("style_label", torch.zeros(n, device=content.device, dtype=torch.long)).long().reshape(-1)
        valid = valid & (labels >= 0)
        anchors = self._sample_style_anchors(labels, valid, batch_size)
        if anchors.numel() == 0:
            return result

        def select(indices):
            return {key: value[indices] if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == n else value
                    for key, value in observations.items()}

        anchor_obs = select(anchors)
        anchor_obs["style_deepmimic"] = style[anchors]
        baseline_obs = dict(anchor_obs)
        baseline_obs["style_deepmimic"] = reference[anchors]
        baseline_obs["style_reference_deepmimic"] = reference[anchors]

        def actions(model, obs):
            features, _ = model._fuse_actor_features(obs)
            return model.actor(features)

        # Reuse this differentiable baseline for reconstruction and all residuals.
        baseline_actions = actions(self, baseline_obs)
        if teacher is not None:
            with torch.no_grad():
                teacher_obs = dict(baseline_obs)
                teacher_obs["style_deepmimic"] = content[anchors]
                teacher_obs["style_reference_deepmimic"] = content[anchors]
                target_actions = actions(teacher, teacher_obs)
            result["action_reconstruction"] = F.mse_loss(baseline_actions, target_actions)
            result["action_reconstruction_anchor_count"] = zero.new_tensor(anchors.numel())

        if not compute_contrastive or "style_label" not in observations or "style_content_id" not in observations:
            return result
        content_ids = observations["style_content_id"].long().reshape(-1)
        pool_valid = valid & (content_ids >= 0)
        same_content = content_ids[anchors, None] == content_ids[None, :]
        same_style = labels[anchors, None] == labels[None, :]
        positives = pool_valid[None, :] & same_style & ~same_content
        negatives = pool_valid[None, :] & ~same_style
        preferred_negatives = negatives & same_content
        negatives = torch.where(preferred_negatives.any(dim=1, keepdim=True), preferred_negatives, negatives)
        paired = positives.any(dim=1) & negatives.any(dim=1) & (content_ids[anchors] >= 0)
        result["motion_residual_pair_fraction"] = paired.float().mean()
        result["motion_residual_anchor_count"] = paired.sum().to(content.dtype)
        if not paired.any():
            return result
        positive_indices = torch.multinomial(positives[paired].float(), 1).squeeze(1)
        negative_indices = torch.multinomial(negatives[paired].float(), 1).squeeze(1)
        paired_anchors = anchors[paired]
        base_obs = select(paired_anchors)
        base_obs["style_deepmimic"] = style[paired_anchors]

        def replace_style(indices):
            obs = dict(base_obs)
            for key, value in observations.items():
                if key.startswith("style_") and torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == n:
                    obs[key] = value[indices]
            obs["style_deepmimic"] = style[indices]
            return obs

        baseline = baseline_actions[paired]
        residual = actions(self, base_obs) - baseline
        positive = actions(self, replace_style(positive_indices)) - baseline
        negative = actions(self, replace_style(negative_indices)) - baseline
        unit = F.normalize(residual, dim=-1, eps=1e-4)
        positive_similarity = (unit * F.normalize(positive, dim=-1, eps=1e-4)).sum(dim=-1)
        negative_similarity = (unit * F.normalize(negative, dim=-1, eps=1e-4)).sum(dim=-1)
        logits = torch.stack((positive_similarity, negative_similarity), dim=1) / temperature
        infonce = F.cross_entropy(logits, torch.zeros(logits.shape[0], device=logits.device, dtype=torch.long))
        distance = F.smooth_l1_loss(residual, positive)
        loss = infonce + positive_distance_coef * distance
        if target_attraction_coef or anchor_margin_coef or residual_norm_coef:
            anchor_losses = self._motion_reference_anchor_losses(
                residual, labels[paired_anchors], observations, valid, anchor_margin
            )
            loss = (
                loss + target_attraction_coef * anchor_losses['target_attraction']
                + anchor_margin_coef * anchor_losses['anchor_margin']
                + residual_norm_coef * anchor_losses['residual_norm']
            )
            result.update({
                'motion_reference_' + key: value.detach()
                for key, value in anchor_losses.items()
            })
        result.update({
            "motion_residual_contrastive": loss,
            "motion_residual_contrastive_loss": loss.detach(),
            "motion_residual_contrastive_infonce": infonce.detach(),
            "motion_residual_positive_distance": distance.detach(),
            "motion_residual_contrastive_accuracy": (positive_similarity > negative_similarity).float().mean().detach(),
            "motion_residual_target_wrong_margin": (positive_similarity - negative_similarity).mean().detach(),
            "motion_residual_rms": residual.detach().square().mean(dim=-1).sqrt().mean(),
        })
        return result

    @staticmethod
    def _motion_reference_anchor_losses(residual, target_labels, observations, valid, margin):
        """Clip-balanced real joint-target anchors; all reference statistics stop-gradient.

        Subtract a class-balanced neutral pose, then compare directions and RMS
        in action units. Class RMS averages per-clip second moments, retaining
        motion amplitude even when opposite phases cancel in a mean pose.
        Degenerate class directions and classes absent from the batch are masked.
        """
        zero = residual.sum() * 0.0
        result = {key: zero for key in (
            'target_attraction', 'anchor_margin', 'residual_norm',
            'accuracy', 'target_wrong_margin', 'generated_to_real_norm_ratio',
            'valid_fraction', 'real_rms',
        )}
        reference = observations.get('style_reference_joint_targets')
        if reference is None:
            raise ValueError('Motion anchors require style_reference_joint_targets from P control')
        labels = observations['style_label'].long().reshape(-1)
        clips = observations.get('style_clip_index')
        if clips is None:
            raise ValueError('Motion anchors require style_clip_index for clip balancing')
        clips = clips.long().reshape(-1)
        if reference.shape != (labels.numel(), residual.shape[-1]):
            raise ValueError('Motion reference joint targets must match batch size and action dimension')
        with torch.no_grad():
            reference = reference.detach()
            mask = valid & (labels >= 0) & (clips >= 0) & torch.isfinite(reference).all(-1)
            classes = torch.unique(labels[mask], sorted=True)
            if classes.numel() < 2:
                return result
            # Group by (style, clip) so repeated frames cannot overweight a clip.
            pairs, inverse = torch.unique(
                torch.stack((labels[mask], clips[mask]), dim=1), dim=0, return_inverse=True
            )
            counts = torch.bincount(inverse).to(reference.dtype)
            clip_means = reference.new_zeros(pairs.shape[0], reference.shape[-1])
            clip_means.index_add_(0, inverse, reference[mask])
            clip_means /= counts[:, None]
            class_means = torch.stack([
                clip_means[pairs[:, 0] == label].mean(0) for label in classes
            ])
            center = class_means.mean(0)
            directions = class_means - center
            direction_valid = directions.norm(dim=-1) > 1e-4
            if direction_valid.sum() < 2:
                return result
            clip_energy = reference.new_zeros(pairs.shape[0])
            clip_energy.index_add_(0, inverse, (reference[mask] - center).square().mean(-1))
            clip_energy /= counts
            class_rms = torch.stack([
                clip_energy[pairs[:, 0] == label].mean().sqrt() for label in classes
            ])
            classes = classes[direction_valid]
            class_rms = class_rms[direction_valid].clamp_min(1e-4)
            directions = F.normalize(directions[direction_valid], dim=-1)
            matches = target_labels[:, None] == classes[None, :]
            usable = matches.any(-1)
            if not usable.any():
                return result
            targets = matches[usable].long().argmax(-1)
        generated = residual[usable]
        similarities = F.normalize(generated, dim=-1, eps=1e-4) @ directions.T
        target_similarity = similarities.gather(1, targets[:, None]).squeeze(1)
        wrong_similarity = similarities.masked_fill(
            F.one_hot(targets, classes.numel()).bool(), -torch.inf
        ).max(-1).values
        target_wrong_margin = target_similarity - wrong_similarity
        rms = generated.square().mean(-1).add(1e-8).sqrt()
        ratio = rms / class_rms[targets]
        result.update({
            'target_attraction': (1.0 - target_similarity).mean(),
            'anchor_margin': F.relu(margin - target_wrong_margin).mean(),
            'residual_norm': F.smooth_l1_loss(ratio.log(), torch.zeros_like(ratio)),
            'accuracy': (similarities.argmax(-1) == targets).float().mean(),
            'target_wrong_margin': target_wrong_margin.mean(),
            'generated_to_real_norm_ratio': ratio.mean(),
            'valid_fraction': usable.float().mean(),
            'real_rms': class_rms[targets].mean(),
        })
        return result

    def _fuse_actor_features(self, observations):
        features = []
        extra_proj_outputs = []

        reference_tensor = next(iter(observations.values()))

        shared_feat, shared_extra = self._encode_stream(self.actor_stream_modules, "actor_", "", observations)
        if shared_feat is not None:
            features.append(shared_feat)
        if shared_extra is not None:
            extra_proj_outputs.extend(shared_extra)

        content_obs = {k: v for k, v in observations.items() if k.startswith("content_")}
        style_obs = {k: v for k, v in observations.items() if k.startswith("style_")}
        if self.use_style_stream and len(content_obs) > 0 and len(style_obs) > 0:
            dual_feat, dual_extra = self._encode_dual_stream(self.actor_stream_modules, "actor_", content_obs, style_obs)
            if dual_feat is not None:
                features.append(dual_feat)
                style_dim = self.actor_stream_dims.get("style_")
                if style_dim is not None:
                    features.append(self._make_zero_stream_feature(reference_tensor, style_dim, self.actor_stream_fallback))
            if dual_extra is not None:
                extra_proj_outputs.extend(dual_extra)
        else:
            content_feat, content_extra = self._encode_stream(self.actor_stream_modules, "actor_", "content_", observations)
            if content_feat is not None:
                features.append(content_feat)
            if content_extra is not None:
                extra_proj_outputs.extend(content_extra)

            style_feat, style_extra = self._encode_stream(self.actor_stream_modules, "actor_", "style_", observations)
            style_dim = self.actor_stream_dims.get("style_")
            if self.use_style_stream and style_feat is not None:
                features.append(style_feat)
                if style_extra is not None:
                    extra_proj_outputs.extend(style_extra)
            elif style_dim is not None:
                features.append(self._make_zero_stream_feature(reference_tensor, style_dim, self.actor_stream_fallback))

        if len(features) == 0:
            return None, None
        fused = torch.cat(features, dim=-1)
        return fused, extra_proj_outputs

    def _fuse_critic_features(self, observations):
        features = []
        extra_proj_outputs = []

        reference_tensor = next(iter(observations.values()))

        shared_feat, shared_extra = self._encode_stream(self.critic_stream_modules, "critic_", "", observations)
        if shared_feat is not None:
            features.append(shared_feat)
        if shared_extra is not None:
            extra_proj_outputs.extend(shared_extra)

        content_obs = {k: v for k, v in observations.items() if k.startswith("content_")}
        style_obs = {k: v for k, v in observations.items() if k.startswith("style_")}
        if self.use_style_stream and len(content_obs) > 0 and len(style_obs) > 0:
            dual_feat, dual_extra = self._encode_dual_stream(self.critic_stream_modules, "critic_", content_obs, style_obs)
            if dual_feat is not None:
                features.append(dual_feat)
                style_dim = self.critic_stream_dims.get("style_")
                if style_dim is not None:
                    features.append(self._make_zero_stream_feature(reference_tensor, style_dim, self.critic_stream_fallback))
            if dual_extra is not None:
                extra_proj_outputs.extend(dual_extra)
        else:
            content_feat, content_extra = self._encode_stream(self.critic_stream_modules, "critic_", "content_", observations)
            if content_feat is not None:
                features.append(content_feat)
            if content_extra is not None:
                extra_proj_outputs.extend(content_extra)

            style_feat, style_extra = self._encode_stream(self.critic_stream_modules, "critic_", "style_", observations)
            style_dim = self.critic_stream_dims.get("style_")
            if self.use_style_stream and style_feat is not None:
                features.append(style_feat)
                if style_extra is not None:
                    extra_proj_outputs.extend(style_extra)
            elif style_dim is not None:
                features.append(self._make_zero_stream_feature(reference_tensor, style_dim, self.critic_stream_fallback))

        if len(features) == 0:
            return None, None
        fused = torch.cat(features, dim=-1)
        return fused, extra_proj_outputs

    def compute_style_action_sensitivity(
        self,
        observations,
        style_labels,
        style_content_ids,
        eps=1e-6,
    ):
        """Measure within-style invariance and cross-style action sensitivity."""
        if not self.use_style_stream or not isinstance(observations, dict):
            return {}
        if style_labels is None or style_content_ids is None:
            return {}

        labels = style_labels.long().reshape(-1)
        content_ids = style_content_ids.long().reshape(-1)
        batch_size = labels.shape[0]
        style_tensors = [
            value
            for key, value in observations.items()
            if key.startswith("style_")
            and key != "style_reference_joint_targets"
            and torch.is_tensor(value)
            and value.is_floating_point()
            and value.ndim > 0
            and value.shape[0] == batch_size
        ]
        if len(style_tensors) == 0 or batch_size <= 1:
            return {}

        same_indices, same_valid = self._select_same_style_reference_indices(
            labels, content_ids
        )
        different_indices, different_valid = self._select_different_style_reference_indices(
            labels
        )
        style_vector = torch.cat(
            [value.detach().reshape(batch_size, -1) for value in style_tensors], dim=-1
        )

        def replace_style(reference_indices):
            return {
                key: value[reference_indices]
                if key.startswith("style_")
                and torch.is_tensor(value)
                and value.ndim > 0
                and value.shape[0] == batch_size
                else value
                for key, value in observations.items()
            }

        previous_states = self._set_generated_feature_contribution_recording(False)
        was_training = self.training
        try:
            self.eval()
            with torch.no_grad():
                base_features, _ = self._fuse_actor_features(observations)
                same_features, _ = self._fuse_actor_features(replace_style(same_indices))
                different_features, _ = self._fuse_actor_features(replace_style(different_indices))
                if base_features is None or same_features is None or different_features is None:
                    return {}
                base_actions = self.actor(base_features)
                same_actions = self.actor(same_features)
                different_actions = self.actor(different_features)

                def pair_stats(paired_actions, reference_indices, valid):
                    if not valid.any():
                        zero = base_actions.new_zeros(())
                        return zero, zero
                    action_delta = torch.norm(
                        base_actions[valid] - paired_actions[valid], p=2, dim=-1
                    )
                    style_delta = torch.sqrt(
                        (
                            style_vector[valid]
                            - style_vector[reference_indices[valid]]
                        ).pow(2).mean(dim=-1)
                    )
                    return action_delta.mean(), (
                        action_delta / style_delta.clamp_min(eps)
                    ).mean()

                same_delta, same_ratio = pair_stats(
                    same_actions, same_indices, same_valid
                )
                different_delta, different_ratio = pair_stats(
                    different_actions, different_indices, different_valid
                )
                return {
                    "style_action_sensitivity": different_delta,
                    "style_action_sensitivity_same_label": same_delta,
                    "style_action_sensitivity_different_label": different_delta,
                    "style_action_sensitivity_same_label_ratio": same_ratio,
                    "style_action_sensitivity_different_label_ratio": different_ratio,
                    "style_action_sensitivity_between_within_ratio": (
                        different_delta / same_delta.clamp_min(eps)
                    ),
                    "style_action_sensitivity_same_pair_fraction": same_valid.float().mean(),
                    "style_action_sensitivity_different_pair_fraction": different_valid.float().mean(),
                }
        finally:
            if was_training:
                self.train()
            self._restore_generated_feature_contribution_recording(previous_states)
    
    def update_distribution(self, observations, call_input_net=True):
        extra_proj_outputs = None
        if call_input_net:
            obs_after_proc, extra_proj_outputs = self._fuse_actor_features(observations)
        else:
            obs_after_proc = observations
        logits = self.actor(obs_after_proc)

        if not self._logits_debug_reported:
            def _tensor_is_finite(tensor):
                return tensor is not None and torch.isfinite(tensor).all()

            logits_finite = _tensor_is_finite(logits)
            obs_after_proc_finite = _tensor_is_finite(obs_after_proc)
            extra_proj_finite = True
            if extra_proj_outputs is not None:
                extra_proj_finite = all(_tensor_is_finite(extra_proj_output) for extra_proj_output in extra_proj_outputs)

            if not logits_finite or not obs_after_proc_finite or not extra_proj_finite:
                print("\n===== First non-finite detected in update_distribution =====")
                print(f"obs_after_proc finite: {obs_after_proc_finite}")
                print(f"extra_proj_outputs finite: {extra_proj_finite}")
                print(f"logits finite: {logits_finite}")

                if not obs_after_proc_finite:
                    print(f"obs_after_proc nan: {torch.isnan(obs_after_proc).any()}")
                    print(f"obs_after_proc inf: {torch.isinf(obs_after_proc).any()}")

                if extra_proj_outputs is not None:
                    for idx, extra_proj_output in enumerate(extra_proj_outputs):
                        print(f"extra_proj_outputs[{idx}] nan: {torch.isnan(extra_proj_output).any()}")
                        print(f"extra_proj_outputs[{idx}] inf: {torch.isinf(extra_proj_output).any()}")
                        print(f"extra_proj_outputs[{idx}] key: idx_{idx}")

                print(f"actor_std finite: {torch.isfinite(self.std).all()}")
                if not torch.isfinite(self.std).all():
                    print(f"actor_std nan: {torch.isnan(self.std).any()}")
                    print(f"actor_std inf: {torch.isinf(self.std).any()}")

                self._try_print_source_h5(observations, fallback_tensor=logits)

                self._logits_debug_reported = True

        try:
            std = self.std.expand_as(logits)
            self.distribution = Normal(logits, std)
        except ValueError as e:
            print(f"Error updating distribution: {e}")
            print(f"Logits: {logits}")
            print(f"Std: {std}")

            for k in observations:
                obs_val = observations[k]
                if obs_val.is_floating_point() or obs_val.is_complex():
                    print(f'{k} nan: {torch.isnan(obs_val).any()}')
                    print(f'{k} inf: {torch.isinf(obs_val).any()}')
                else:
                    print(f'{k} nan: False (non-floating dtype={obs_val.dtype})')
                    print(f'{k} inf: False (non-floating dtype={obs_val.dtype})')

            # check if any nan or inf in logits or std
            print(f"Logits nan: {torch.isnan(logits).any()}")
            print(f"Logits inf: {torch.isinf(logits).any()}")
            print(f"Std nan: {torch.isnan(std).any()}")
            print(f"Std inf: {torch.isinf(std).any()}")
            self._try_print_source_h5(observations, fallback_tensor=logits)
            raise e

    def act(self, observations, call_input_net=True, **kwargs):
        self.update_distribution(observations, call_input_net=call_input_net)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations, call_input_net=True, monitor_activations=False):
        # Register activation hooks if monitoring is enabled
        if monitor_activations:
            self.register_activation_hooks()
            
        extra_proj_outputs = None
        if call_input_net:
            obs_after_proc, extra_proj_outputs = self._fuse_actor_features(observations)
        else:
            obs_after_proc = observations
        logits = self.actor(obs_after_proc)
        
        # Print activation statistics if monitoring is enabled
        if monitor_activations:
            self.print_activation_stats()
            self.remove_activation_hooks()
            
        return logits

    def evaluate(self, critic_observations, call_input_net=True, monitor_activations=False, **kwargs):
        # Register activation hooks if monitoring is enabled
        if monitor_activations:
            self.register_activation_hooks()
            
        extra_proj_outputs = None
        if call_input_net:
            crit_after_proc, extra_proj_outputs = self._fuse_critic_features(critic_observations)
        else:
            crit_after_proc = critic_observations
        value = self.critic(crit_after_proc)
        
        # Print activation statistics if monitoring is enabled
        if monitor_activations:
            self.print_activation_stats()
            self.remove_activation_hooks()
            
        # if self.normalise_value:
        #     self.value_normalisation.inverse(value)
        return value

    # def learn_value(self, values):
    #     if self.normalise_value:
    #         self.value_normalisation.update(values.view(-1, 1))

    def register_activation_hooks(self):
        """Register forward hooks on each layer to track activations."""
        # Clear any existing hooks
        self.remove_activation_hooks()
        self.activation_values = {}
        
        # Hook function to save activations
        def hook_fn(name):
            def hook(module, input, output):
                self.activation_values[name] = output.detach()
            return hook
        
        # Register hooks for actor layers
        actor_modules = [self.actor] if isinstance(self.actor, nn.Linear) else [m for m in self.actor if isinstance(m, nn.Linear)]
        for i, module in enumerate(actor_modules):
            hook = module.register_forward_hook(hook_fn(f"actor_layer_{i}"))
            self.activation_hooks.append(hook)
            
        # Register hooks for critic layers
        critic_modules = [self.critic] if isinstance(self.critic, nn.Linear) else [m for m in self.critic if isinstance(m, nn.Linear)]
        for i, module in enumerate(critic_modules):
            hook = module.register_forward_hook(hook_fn(f"critic_layer_{i}"))
            self.activation_hooks.append(hook)
    
    def remove_activation_hooks(self):
        """Remove all registered forward hooks."""
        for hook in self.activation_hooks:
            hook.remove()
        self.activation_hooks = []
    
    def print_activation_stats(self):
        """Print statistics of activations in each layer."""
        if not self.activation_values:
            print("No activation values recorded. Call register_activation_hooks() before forward pass.")
            return
            
        print("\n===== Activation Statistics =====")
        for name, activation in sorted(self.activation_values.items()):
            act_mean = activation.mean().item()
            act_min = activation.min().item()
            act_max = activation.max().item()
            act_std = activation.std().item()
            print(f"{name:20s}: mean={act_mean:.6f}, min={act_min:.6f}, max={act_max:.6f}, std={act_std:.6f}")
        print("=================================\n")

def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None
