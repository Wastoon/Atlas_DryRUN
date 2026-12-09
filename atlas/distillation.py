"""Few-Step Self-Gradient Forcing (SGF) Distillation with Causal DMD & Multi-Layer Critic GAN (§F.4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from atlas.flags import BlockRole, BlockSpec, SequenceLayout
from atlas.layers import GlobalKVCache
from atlas.modalities import TokenBatch
from atlas.model import AtlasModel
from atlas.objectives import PosedViewSample
from atlas.rollout import TargetViewQuery


class CriticAdversarialHead(nn.Module):
    """Multi-layer Critic discriminator head (§F.4 'Adversarial loss'):
    Reads critic features after three intermediate layers (12, 16, 20 in 32-layer 14B;
    proportionally mapped for smaller models), averages over generated-view tokens,
    applies parameter-free LayerNorm to each, concatenates, and maps via a zero-init linear layer.
    """

    def __init__(self, width: int, tap_layers: Tuple[int, int, int]) -> None:
        super().__init__()
        self.tap_layers = tap_layers
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.classifier = nn.Linear(3 * width, 1)
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    @staticmethod
    def default_taps_for_depth(num_layers: int) -> Tuple[int, int, int]:
        if num_layers >= 32:
            return (12, 16, 20)
        l1 = max(1, round(num_layers * 12 / 32))
        l2 = max(l1 + 1, min(num_layers, round(num_layers * 16 / 32)))
        l3 = max(l2 + 1, min(num_layers, round(num_layers * 20 / 32)))
        return (min(l1, num_layers), min(l2, num_layers), min(l3, num_layers))

    def forward(
        self,
        intermediates: Dict[int, torch.Tensor],
        generated_token_mask: torch.Tensor,
    ) -> torch.Tensor:
        pooled: List[torch.Tensor] = []
        for l_idx in self.tap_layers:
            feat = intermediates[l_idx]  # [S, d]
            sub = feat[generated_token_mask]
            avg = sub.mean(dim=0, keepdim=True)
            pooled.append(self.norm(avg))
        concat = torch.cat(pooled, dim=-1)  # [1, 3*d]
        return self.classifier(concat).squeeze()


@dataclass
class SGFRecordedRollout:
    """Autoregressive student trajectory captured during Pass 1 (no gradients)."""

    generated_clean_latents: List[torch.Tensor]  # [gh, gw, d_z] per generated view
    exit_noisy_latents: List[torch.Tensor]  # [gh, gw, d_z] noisy input at shared exit step
    exit_timestep: float
    exit_step_index: int


class SelfGradientForcingDistiller:
    """Implements World Labs' SGF few-step distillation recipe (§F.4):
    - Pass 1 (no grad): 8-step consistency sampler rollout with shared random exit step k in {1..8}.
    - Pass 2 (parallel replay): single compiled teacher-forcing replay over student's own rollout
      computing guided block-causal Teacher + Critic DMD gradient and logistic adversarial loss.
    """

    def __init__(
        self,
        student: AtlasModel,
        teacher: AtlasModel,
        critic: AtlasModel,
        adv_head: Optional[CriticAdversarialHead] = None,
        num_consistency_steps: int = 8,
        teacher_cfg_scale: float = 2.5,
        lambda_adv: float = 0.003,
        critic_disc_weight: float = 0.01,
    ) -> None:
        self.student = student
        self.teacher = teacher
        self.critic = critic
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        taps = CriticAdversarialHead.default_taps_for_depth(critic.config.num_layers)
        self.adv_head = adv_head or CriticAdversarialHead(critic.config.width, taps)
        self.num_consistency_steps = num_consistency_steps
        self.teacher_cfg_scale = teacher_cfg_scale
        self.lambda_adv = lambda_adv
        self.critic_disc_weight = critic_disc_weight

    @torch.no_grad()
    def student_rollout_with_exit(
        self,
        conditioning_views: Sequence[PosedViewSample],
        target_queries: Sequence[TargetViewQuery],
        text_hidden: Optional[torch.Tensor] = None,
        exit_step: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> SGFRecordedRollout:
        """8-step consistency sampler with shared uniform exit jump k in {1..8} (§F.4)."""
        dev = next(self.student.parameters()).device
        dt = next(self.student.parameters()).dtype
        dz = self.student.config.latent_channels

        if exit_step is None:
            exit_k = int(
                torch.randint(1, self.num_consistency_steps + 1, (1,), generator=generator).item()
            )
        else:
            exit_k = max(1, min(self.num_consistency_steps, exit_step))

        schedule = torch.linspace(1.0, 0.0, self.num_consistency_steps + 1, device=dev)
        t_exit = float(schedule[exit_k - 1].item())

        cache = GlobalKVCache()
        if text_hidden is not None and text_hidden.shape[0] > 0:
            self.student.commit_clean_block_to_cache(
                self.student.text_projector(text_hidden.to(device=dev, dtype=dt)), cache
            )
        for vw in conditioning_views:
            v_blk = self.student.view_embedder(
                vw.latent.to(device=dev, dtype=dt), 0.0, vw.timestamp, vw.camera, vw.cam_to_world
            )
            self.student.commit_clean_block_to_cache(v_blk, cache)

        gen_clean: List[torch.Tensor] = []
        exit_noisy: List[torch.Tensor] = []

        for q in target_queries:
            gh, gw = q.latent_grid_hw
            z = torch.randn((gh, gw, dz), device=dev, dtype=dt, generator=generator)

            recorded_z_exit = z
            x_est = z
            for step_idx in range(exit_k):
                t_cur = float(schedule[step_idx].item())
                t_next = float(schedule[step_idx + 1].item())
                if step_idx == exit_k - 1:
                    recorded_z_exit = z.clone()

                blk = self.student.view_embedder(z, t_cur, q.timestamp, q.camera, q.cam_to_world)
                x_est = self.student.predict_block_with_cache(blk, cache).reshape(gh, gw, dz)

                if step_idx < exit_k - 1 and t_next > 0.0:
                    # Consistency sampler re-noising step to t_next
                    eps = torch.randn(z.shape, device=dev, dtype=dt, generator=generator)
                    z = (1.0 - t_next) * x_est + t_next * eps

            # After exit_k steps, jump directly to clean estimate x_est
            gen_clean.append(x_est.detach())
            exit_noisy.append(recorded_z_exit.detach())

            clean_blk = self.student.view_embedder(x_est, 0.0, q.timestamp, q.camera, q.cam_to_world)
            self.student.commit_clean_block_to_cache(clean_blk, cache)

        return SGFRecordedRollout(
            generated_clean_latents=gen_clean,
            exit_noisy_latents=exit_noisy,
            exit_timestep=t_exit,
            exit_step_index=exit_k,
        )

    def _build_replay_sequence(
        self,
        net: AtlasModel,
        conditioning_views: Sequence[PosedViewSample],
        context_clean_latents: Sequence[torch.Tensor],
        noisy_latents: Sequence[torch.Tensor],
        target_queries: Sequence[TargetViewQuery],
        t_noise: float,
        text_hidden: Optional[torch.Tensor],
        drop_cond: bool = False,
    ) -> Tuple[TokenBatch, SequenceLayout, List[Tuple[int, int]], torch.Tensor]:
        dev = next(net.parameters()).device
        dt = next(net.parameters()).dtype

        blocks: List[TokenBatch] = []
        specs: List[BlockSpec] = []

        if text_hidden is not None and (not drop_cond) and text_hidden.shape[0] > 0:
            t_blk = net.text_projector(text_hidden.to(device=dev, dtype=dt))
            blocks.append(t_blk)
            specs.append(BlockSpec("text", BlockRole.INPUT, t_blk.num_tokens, order_index=0))

        # Conditioning views stay context but are excluded from DMD & discriminator pooling (§F.4)
        for vw in conditioning_views:
            cam = None if drop_cond else vw.camera
            c2w = None if drop_cond else vw.cam_to_world
            c_blk = net.view_embedder(
                vw.latent.to(device=dev, dtype=dt), 0.0, vw.timestamp, cam, c2w
            )
            blocks.append(c_blk)
            specs.append(BlockSpec("view", BlockRole.INPUT, c_blk.num_tokens, order_index=0))

        M = len(target_queries)
        for idx in range(M - 1):
            q = target_queries[idx]
            cam = None if drop_cond else q.camera
            c2w = None if drop_cond else q.cam_to_world
            ctx_blk = net.view_embedder(
                context_clean_latents[idx].to(device=dev, dtype=dt), 0.0, q.timestamp, cam, c2w
            )
            blocks.append(ctx_blk)
            specs.append(BlockSpec("view", BlockRole.CLEAN_OUTPUT, ctx_blk.num_tokens, order_index=idx + 1))

        cursor = sum(b.num_tokens for b in blocks)
        noisy_slices: List[Tuple[int, int]] = []
        for idx in range(M):
            q = target_queries[idx]
            cam = None if drop_cond else q.camera
            c2w = None if drop_cond else q.cam_to_world
            n_blk = net.view_embedder(
                noisy_latents[idx].to(device=dev, dtype=dt), t_noise, q.timestamp, cam, c2w
            )
            blocks.append(n_blk)
            specs.append(BlockSpec("view", BlockRole.NOISY_OUTPUT, n_blk.num_tokens, order_index=idx + 1))
            noisy_slices.append((cursor, cursor + n_blk.num_tokens))
            cursor += n_blk.num_tokens

        layout = SequenceLayout(specs)
        batch = TokenBatch.concat(blocks)
        gen_mask = torch.zeros(batch.num_tokens, device=dev, dtype=torch.bool)
        for s0, s1 in noisy_slices:
            gen_mask[s0:s1] = True
        return batch, layout, noisy_slices, gen_mask

    def student_replay_loss(
        self,
        conditioning_views: Sequence[PosedViewSample],
        target_queries: Sequence[TargetViewQuery],
        recorded: SGFRecordedRollout,
        text_hidden: Optional[torch.Tensor] = None,
        dmd_noise_level: float = 0.5,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Parallel replay pass computing L_G = L_DMD + lambda_adv * L_adv (§F.4)."""
        dev = next(self.student.parameters()).device
        dt = next(self.student.parameters()).dtype

        # Student recomputes forward pass over recorded sequence (gradients flow through KV & x_hat)
        stu_batch, stu_layout, stu_slices, _ = self._build_replay_sequence(
            self.student,
            conditioning_views,
            recorded.generated_clean_latents,
            recorded.exit_noisy_latents,
            target_queries,
            recorded.exit_timestep,
            text_hidden,
            drop_cond=False,
        )
        stu_preds_all = self.student(stu_batch, stu_layout)

        stu_x_hats: List[torch.Tensor] = []
        noisy_for_dmd: List[torch.Tensor] = []
        for idx, (s0, s1) in enumerate(stu_slices):
            gh, gw = target_queries[idx].latent_grid_hw
            x_hat = stu_preds_all[s0:s1].reshape(gh, gw, -1)
            stu_x_hats.append(x_hat)
            eps = torch.randn(x_hat.shape, device=dev, dtype=dt, generator=generator)
            noisy_for_dmd.append((1.0 - dmd_noise_level) * x_hat + dmd_noise_level * eps)

        # Guided block-causal Teacher score vs block-causal Critic score (DMD distribution matching)
        with torch.no_grad():
            t_cond_b, t_cond_l, t_cond_s, _ = self._build_replay_sequence(
                self.teacher,
                conditioning_views,
                recorded.generated_clean_latents,
                [z.detach() for z in noisy_for_dmd],
                target_queries,
                dmd_noise_level,
                text_hidden,
                drop_cond=False,
            )
            t_uncond_b, t_uncond_l, t_uncond_s, _ = self._build_replay_sequence(
                self.teacher,
                conditioning_views,
                recorded.generated_clean_latents,
                [z.detach() for z in noisy_for_dmd],
                target_queries,
                dmd_noise_level,
                text_hidden,
                drop_cond=True,
            )
            x_t_cond = self.teacher(t_cond_b, t_cond_l)
            x_t_uncond = self.teacher(t_uncond_b, t_uncond_l)

            c_b_ng, c_l_ng, c_s_ng, _ = self._build_replay_sequence(
                self.critic,
                conditioning_views,
                recorded.generated_clean_latents,
                [z.detach() for z in noisy_for_dmd],
                target_queries,
                dmd_noise_level,
                text_hidden,
                drop_cond=False,
            )
            x_critic_ng = self.critic(c_b_ng, c_l_ng)

        dmd_losses: List[torch.Tensor] = []
        for idx in range(len(target_queries)):
            gh, gw = target_queries[idx].latent_grid_hw
            tc0, tc1 = t_cond_s[idx]
            tu0, tu1 = t_uncond_s[idx]
            cs0, cs1 = c_s_ng[idx]

            xt_c = x_t_cond[tc0:tc1].reshape(gh, gw, -1)
            xt_u = x_t_uncond[tu0:tu1].reshape(gh, gw, -1)
            xt_guided = xt_u + self.teacher_cfg_scale * (xt_c - xt_u)
            xc = x_critic_ng[cs0:cs1].reshape(gh, gw, -1)

            # DMD surrogate loss whose gradient w.r.t. stu_x_hat equals (stu_x_hat -> xt_guided - xc)
            dmd_target = (stu_x_hats[idx].detach() + (xt_guided - xc)).detach()
            dmd_losses.append(0.5 * (stu_x_hats[idx] - dmd_target).pow(2).mean())

        l_dmd = torch.stack(dmd_losses).mean()

        # Non-saturating logistic adversarial generator loss from Critic multi-layer head
        c_b, c_l, _, gen_mask = self._build_replay_sequence(
            self.critic,
            conditioning_views,
            recorded.generated_clean_latents,
            noisy_for_dmd,
            target_queries,
            dmd_noise_level,
            text_hidden,
            drop_cond=False,
        )
        _, inter = self.critic.forward_backbone(
            c_b,
            global_mask=c_l.build_mask(is_global=True, device=dev),
            local_mask=c_l.build_mask(is_global=False, device=dev),
            return_intermediate_layers=self.adv_head.tap_layers,
        )
        fake_logit = self.adv_head(inter, gen_mask)
        l_adv = F.softplus(-fake_logit)
        total = l_dmd + self.lambda_adv * l_adv
        return total, {
            "loss_sgf_total": float(total.detach().item()),
            "loss_dmd": float(l_dmd.detach().item()),
            "loss_adv_g": float(l_adv.detach().item()),
        }
