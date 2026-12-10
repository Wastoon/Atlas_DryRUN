"""Comprehensive unit test suite verifying mathematical theorems & architectural invariants of Atlas (arXiv:2612.12474)."""

from __future__ import annotations

import copy
import math
import unittest

import torch

from atlas import (
    Atlas3DConfig,
    Atlas3DModel,
    AtlasConfig,
    AtlasModel,
    AtlasRolloutEngine,
    BrownConradyCamera,
    EquidistantFisheyeCamera,
    GaussianCloud,
    GlobalKVCache,
    KannalaBrandtCamera,
    PatchLatentCodec,
    PinholeCamera,
    PosedViewSample,
    RICEAndRoPEConditioner,
    SelfGradientForcingDistiller,
    SequenceLayout,
    TargetViewQuery,
    TokenBatch,
    TokenFlags,
    arrange_views_in_lane_order,
    bit_reversal_permutation,
    build_ray_frames,
    compute_packed_teacher_forcing_loss,
    count_active_rope_bands,
    filter_depth_context,
    generate_procedural_4d_world,
    invert_se3,
    merge_gaussians_in_voxels,
    pack_layouts,
    patch_grid_coordinates,
    resolution_shift_mu,
    sample_covisibility_dfs_path,
    sample_rectified_flow_timesteps,
    scene_to_training_sample,
    stop_gradient_cap,
)


def _random_se3(seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    A = torch.randn((3, 3), generator=gen)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diag(R)).unsqueeze(0)
    if torch.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    G = torch.eye(4, dtype=torch.float32)
    G[:3, :3] = Q
    G[:3, 3] = torch.randn(3, generator=gen) * 3.5
    return G


class TestAtlasPaperInvariants(unittest.TestCase):
    def test_01_model_architecture_table_e2_parameter_formulas(self) -> None:
        """Verify Atlas-5B and Atlas-14B layer parameter counts match Table E2 (193M/5.40B & 428M/13.7B)."""
        for cfg, expected_layer_m, expected_total_b in [
            (AtlasConfig.atlas_5b(), 193, 5.40),
            (AtlasConfig.atlas_14b(), 428, 13.7),
        ]:
            d = cfg.width
            q_dim = cfg.num_query_heads * cfg.head_dim
            kv_dim = cfg.num_kv_heads * cfg.head_dim
            ff_dim = cfg.ffn_width
            # Per-layer params: W_in + W_attn_out + W_ff_out (no biases, scale-free RMSNorm)
            per_layer = d * (q_dim + 2 * kv_dim + 2 * ff_dim) + q_dim * d + ff_dim * d
            all_layers = per_layer * cfg.num_layers
            self.assertAlmostEqual(per_layer / 1e6, expected_layer_m, delta=1.5)
            self.assertAlmostEqual(all_layers / 1e9, expected_total_b, delta=0.06)

    def test_02_theorem_e1_global_se3_invariance_of_rice(self) -> None:
        """Theorem E.1: Common rigid transform G in SE(3) leaves RICE attention logits & value transport unchanged."""
        torch.manual_seed(7)
        cond = RICEAndRoPEConditioner()
        cam = PinholeCamera(fx=120.0, fy=120.0, cx=32.0, cy=32.0)
        uv, rc = patch_grid_coordinates(64, 64, stride=16, centered_rope=True)

        c2w_1 = _random_se3(11)
        c2w_2 = _random_se3(22)
        T1 = build_ray_frames(cam, c2w_1, uv)
        T2 = build_ray_frames(cam, c2w_2, uv)
        T_orig = torch.cat([T1, T2], dim=0)

        G = _random_se3(99)
        T_moved = torch.einsum("ij,sjk->sik", G, T_orig)

        S_tok = T_orig.shape[0]
        q = torch.randn((S_tok, 2, 128))
        k = torch.randn((S_tok, 2, 128))
        v = torch.randn((S_tok, 2, 128))
        ts = torch.cat([torch.zeros(16), torch.ones(16) * 0.5])
        rc_all = torch.cat([rc, rc], dim=0)
        flags = torch.full((S_tok,), int(TokenFlags.posed_view()), dtype=torch.int64)

        q1, k1 = cond.transform_qk(q, k, ts, rc_all, T_orig, flags)
        q2, k2 = cond.transform_qk(q, k, ts, rc_all, T_moved, flags)

        logits_1 = torch.einsum("ihd,jhd->hij", q1, k1)
        logits_2 = torch.einsum("ihd,jhd->hij", q2, k2)
        self.assertTrue(torch.allclose(logits_1, logits_2, atol=1e-4, rtol=1e-4))

        # Check GTA value transport SE(3) invariance as well
        weights = torch.softmax(logits_1 / 8.0, dim=-1)
        v1 = cond.transport_values(v, T_orig, flags)
        v2 = cond.transport_values(v, T_moved, flags)
        agg1 = torch.einsum("hij,jhd->ihd", weights, v1)
        agg2 = torch.einsum("hij,jhd->ihd", weights, v2)
        out1 = cond.inverse_transport_output(agg1, T_orig, flags)
        out2 = cond.inverse_transport_output(agg2, T_moved, flags)
        self.assertTrue(torch.allclose(out1, out2, atol=1e-4, rtol=1e-4))

    def test_03_theorem_e3_null_reflection_margin_and_norm_preservation(self) -> None:
        """Theorem E.3 & Lemma E.4: det(S) = -1, ||M - S||_F >= 2 per group, and null K norm is preserved."""
        cond = RICEAndRoPEConditioner()
        S_mat = cond.null_reflection
        self.assertAlmostEqual(float(torch.linalg.det(S_mat).item()), -1.0, places=6)
        self.assertTrue(torch.allclose(S_mat.T @ S_mat, torch.eye(4), atol=1e-6))

        for seed in range(10):
            Ti = _random_se3(seed * 2 + 1)
            Tj = _random_se3(seed * 2 + 2)
            M_ij = invert_se3(Ti) @ Tj
            frob_sq = float(((M_ij - S_mat) ** 2).sum().item())
            self.assertGreaterEqual(frob_sq, 4.0 - 1e-5)

        # Check norm preservation on unposed tokens
        q = torch.randn((8, 2, 128))
        k = torch.randn((8, 2, 128))
        ts = torch.zeros(8)
        rc = torch.zeros((8, 2))
        eye = torch.eye(4).unsqueeze(0).expand(8, -1, -1)
        flags = torch.full((8,), int(TokenFlags.unposed_view()), dtype=torch.int64)
        _, k_tilde = cond.transform_qk(q, k, ts, rc, eye, flags)
        self.assertTrue(
            torch.allclose(
                torch.linalg.norm(k[..., 108:], dim=-1),
                torch.linalg.norm(k_tilde[..., 108:], dim=-1),
                atol=1e-5,
            )
        )

    def test_04_central_cameras_produce_right_handed_so3_ray_frames(self) -> None:
        """All 4 central camera models produce valid right-handed SO(3) ray frames (det = +1)."""
        cameras = [
            PinholeCamera(100.0, 100.0, 32.0, 32.0),
            BrownConradyCamera(100.0, 100.0, 32.0, 32.0, k1=-0.12, k2=0.03, p1=0.005),
            EquidistantFisheyeCamera(64.0, 64.0, 32.0, 32.0),
            KannalaBrandtCamera(64.0, 64.0, 32.0, 32.0, k1=0.05, k2=-0.01),
        ]
        uv, _ = patch_grid_coordinates(64, 64, stride=16)
        c2w = _random_se3(42)
        for cam in cameras:
            T = build_ray_frames(cam, c2w, uv)
            R = T[:, :3, :3]
            dets = torch.linalg.det(R)
            self.assertTrue(torch.allclose(dets, torch.ones_like(dets), atol=1e-5))
            gram = torch.matmul(R.transpose(-1, -2), R)
            eye3 = torch.eye(3).unsqueeze(0).expand_as(gram)
            self.assertTrue(torch.allclose(gram, eye3, atol=1e-4))

    def test_05_equation_e2_active_rope_bands_and_equation_f3_shift(self) -> None:
        """Verify exact numerical examples cited in §E.1.5 (4 & 10 bands) and §F.1 (mu = 1.10, 1.79, 2.42)."""
        self.assertEqual(count_active_rope_bands(num_bands=20, extent=16.0, theta=1e4), 4)
        self.assertEqual(count_active_rope_bands(num_bands=20, extent=256.0, theta=1e4), 10)

        self.assertAlmostEqual(resolution_shift_mu(256), 1.10, places=2)
        self.assertAlmostEqual(resolution_shift_mu(1024), 1.79, places=2)
        self.assertAlmostEqual(resolution_shift_mu(3600), 2.42, places=2)

        t_samples = sample_rectified_flow_timesteps([256] * 2000, pure_noise_prob=0.10)
        frac_ones = float((t_samples == 1.0).to(torch.float32).mean().item())
        self.assertTrue(0.07 <= frac_ones <= 0.14)

    def test_06_double_sequence_teacher_forcing_mask_and_merged_ranges(self) -> None:
        """Verify 2V-1 teacher forcing layout masks and merged range bound R <= 3V (§F.1 & §G.2)."""
        V = 5
        lay = SequenceLayout.teacher_forcing(
            num_text_tokens=6,
            num_anchor_tokens=4,
            view_grids=[(2, 2)] * V,
        )
        # 2 input blocks + (V-1) clean views + V noisy views = 2 + 2V - 1
        self.assertEqual(len(lay.blocks), 2 + 2 * V - 1)
        g_ranges = lay.build_ranges(is_global=True)
        self.assertLessEqual(len(g_ranges), 3 * V + 2)

        g_mask = lay.build_mask(is_global=True)
        # Check noisy_3 (order_index=3): attends to inputs, clean_1, clean_2, and itself;
        # MUST NOT attend to clean_3, clean_4, or any other noisy_j!
        noisy_blocks = [i for i, b in enumerate(lay.blocks) if b.role.value == "noisy_output"]
        clean_blocks = [i for i, b in enumerate(lay.blocks) if b.role.value == "clean_output"]
        n3_idx = noisy_blocks[2]
        c3_idx = clean_blocks[2]
        c2_idx = clean_blocks[1]
        n2_idx = noisy_blocks[1]

        q0, q1 = lay.offsets[n3_idx]
        self.assertTrue(bool(g_mask[q0:q1, 0:10].all()))  # inputs
        self.assertTrue(bool(g_mask[q0:q1, lay.offsets[c2_idx][0] : lay.offsets[c2_idx][1]].all()))  # clean_2
        self.assertTrue(bool(g_mask[q0:q1, q0:q1].all()))  # self
        self.assertFalse(bool(g_mask[q0:q1, lay.offsets[c3_idx][0] : lay.offsets[c3_idx][1]].any()))  # NOT clean_3
        self.assertFalse(bool(g_mask[q0:q1, lay.offsets[n2_idx][0] : lay.offsets[n2_idx][1]].any()))  # NOT noisy_2

    def test_07_mup_zero_initialization_invariants(self) -> None:
        """§E.3: At init, Q slice is zero, gate alpha=0 for modulated views (1 for text), and x_hat=0."""
        cfg = AtlasConfig.atlas_dryrun_tiny(latent_channels=16)
        model = AtlasModel(cfg)
        model.eval()

        txt = model.text_projector(torch.randn(5, cfg.text_dim))
        vw = model.view_embedder(torch.randn(2, 2, 16), noise_level=0.7, timestamp=0.0)
        batch = TokenBatch.concat([txt, vw])

        gamma, beta, alpha = model.modulation(batch.noise_levels, batch.flags)
        self.assertTrue(torch.allclose(alpha[:5], torch.ones_like(alpha[:5])))
        self.assertTrue(torch.allclose(alpha[5:], torch.zeros_like(alpha[5:])))

        lay = SequenceLayout.inference_prefix(5, 0, [], active_noisy_grid=(2, 2))
        x_hat = model(batch, lay)
        self.assertTrue(torch.allclose(x_hat, torch.zeros_like(x_hat)))

    def test_08_sequence_packing_strict_equivalence(self) -> None:
        """§G.1: Packed heterogeneous sequences produce exact same outputs as standalone evaluation."""
        torch.manual_seed(12)
        cfg = AtlasConfig.atlas_dryrun_tiny(latent_channels=16)
        model = AtlasModel(cfg)
        # Perturb zero-init weights slightly so outputs are non-trivial
        with torch.no_grad():
            model.x_pred_head.weight.normal_(0.0, 0.05)
            model.modulation.out_proj.weight.normal_(0.0, 0.05)
        model.eval()

        b1 = TokenBatch.concat(
            [
                model.text_projector(torch.randn(4, cfg.text_dim)),
                model.view_embedder(torch.randn(2, 2, 16), noise_level=0.4),
            ]
        )
        l1 = SequenceLayout.inference_prefix(4, 0, [], active_noisy_grid=(2, 2))

        b2 = TokenBatch.concat(
            [
                model.text_projector(torch.randn(3, cfg.text_dim)),
                model.view_embedder(torch.randn(2, 3, 16), noise_level=0.0),
                model.view_embedder(torch.randn(2, 3, 16), noise_level=0.8),
            ]
        )
        l2 = SequenceLayout.inference_prefix(3, 0, [(2, 3)], active_noisy_grid=(2, 3))

        out1 = model(b1, l1)
        out2 = model(b2, l2)

        packed_lay = pack_layouts([l1, l2], pad_to=b1.num_tokens + b2.num_tokens + 4)
        packed_batch = TokenBatch.concat([b1, b2], pad_to=packed_lay.padded_length)
        out_packed = model(packed_batch, packed_lay)

        s1 = b1.num_tokens
        s2 = s1 + b2.num_tokens
        self.assertTrue(torch.allclose(out1, out_packed[:s1], atol=1e-5))
        self.assertTrue(torch.allclose(out2, out_packed[s1:s2], atol=1e-5))

    def test_09_global_kv_cache_matches_full_block_causal_forward(self) -> None:
        """§E.3: Incremental Global-layer KV caching produces exact same x_hat as full block-causal pass."""
        torch.manual_seed(21)
        cfg = AtlasConfig.atlas_dryrun_tiny(latent_channels=16)
        model = AtlasModel(cfg)
        with torch.no_grad():
            model.x_pred_head.weight.normal_(0.0, 0.05)
            model.modulation.out_proj.weight.normal_(0.0, 0.05)
            for layer in model.layers:
                layer.w_in.weight[: layer.q_dim].normal_(0.0, 0.05)
        model.eval()

        cam = PinholeCamera(80.0, 80.0, 16.0, 16.0)
        txt = model.text_projector(torch.randn(4, cfg.text_dim))
        v1 = model.view_embedder(torch.randn(2, 2, 16), 0.0, 0.0, cam, _random_se3(1))
        v2 = model.view_embedder(torch.randn(2, 2, 16), 0.0, 0.25, cam, _random_se3(2))
        v3_noisy = model.view_embedder(torch.randn(2, 2, 16), 0.65, 0.50, cam, _random_se3(3))

        full_batch = TokenBatch.concat([txt, v1, v2, v3_noisy])
        full_lay = SequenceLayout.inference_prefix(4, 0, [(2, 2), (2, 2)], active_noisy_grid=(2, 2))
        full_out = model(full_batch, full_lay)[-4:]

        cache = GlobalKVCache()
        model.commit_clean_block_to_cache(txt, cache)
        model.commit_clean_block_to_cache(v1, cache)
        model.commit_clean_block_to_cache(v2, cache)
        # Only even Global layers are stored in cache
        self.assertEqual(sorted(cache.keys.keys()), [0, 2, 4])
        cached_out = model.predict_block_with_cache(v3_noisy, cache)
        self.assertTrue(torch.allclose(full_out, cached_out, atol=1e-5))

    def test_10_rollout_orders_and_hierarchical_rollout(self) -> None:
        """§E.4: Bit-reversal permutation and Sequential / Bit-Reversal / Sliding / Hierarchical rollouts."""
        self.assertEqual(bit_reversal_permutation(8), [0, 4, 2, 6, 1, 5, 3, 7])

        cfg = AtlasConfig.atlas_dryrun_tiny(latent_channels=16)
        model = AtlasModel(cfg)
        model.eval()
        engine = AtlasRolloutEngine(model, num_steps=3, camera_cfg_scale=1.5)

        cam = PinholeCamera(64.0, 64.0, 16.0, 16.0)
        inp = [PosedViewSample(torch.randn(2, 2, 16), 0.0, cam, _random_se3(1))]
        queries = [TargetViewQuery((2, 2), float(i) * 0.1, cam, _random_se3(i + 2)) for i in range(6)]

        r_seq = engine.rollout_sequential(inp, queries)
        r_win = engine.rollout_sequential(inp, queries, sliding_window=2)
        r_bit = engine.rollout_bit_reversal(inp, queries)
        r_hier = engine.rollout_hierarchical(inp, queries, keyframe_stride=3)

        for res in (r_seq, r_win, r_bit, r_hier):
            self.assertEqual(len(res), 6)
            self.assertEqual(res[0].shape, (2, 2, 16))

    def test_11_atlas3d_depth_scheduled_sampling_gaussians_and_voxel_merge(self) -> None:
        """§D.1: Atlas-3D two-pass scheduled sampling, ~84k conv refiner, voxel merge, and loss capping."""
        torch.manual_seed(33)
        cfg = AtlasConfig.atlas_dryrun_tiny(latent_channels=16)
        backbone = AtlasModel(cfg)
        atlas3d = Atlas3DModel(backbone, Atlas3DConfig())

        conv_params = sum(p.numel() for p in atlas3d.gs_refine_conv.parameters())
        self.assertTrue(70_000 <= conv_params <= 95_000, f"Expected ~84k conv params, got {conv_params}")

        codec = PatchLatentCodec(in_channels=3, latent_channels=16, patch_stride=16)
        scene = generate_procedural_4d_world(num_views=3, height=32, width=32, seed=5)
        lats = codec.encode(scene.rgb_images)
        views = [
            PosedViewSample(lats[i], scene.timestamps[i], scene.cameras[i], scene.cam_to_worlds[i])
            for i in range(3)
        ]

        loss_d, metrics_d = atlas3d.two_pass_scheduled_sampling_loss(
            views,
            [scene.depth_maps[i] for i in range(3)],
            [scene.valid_masks[i] for i in range(3)],
        )
        loss_d.backward()
        self.assertGreater(metrics_d["loss_depth"], -1.0)

        # Inference autoregressive depth + confidence context filtering
        atlas3d.eval()
        pred_d, pred_c = atlas3d.infer_depths_autoregressive(views, image_hw=(32, 32))
        self.assertEqual(len(pred_d), 3)
        self.assertEqual(pred_d[0].shape, (32, 32))
        self.assertTrue(bool((pred_c[0] >= 1.0).all()))

        filtered, keep = filter_depth_context(
            torch.zeros(4, 4),
            torch.tensor([[-10.0, 3.0, 3.0, -10.0]] * 4),
            confidence_threshold=5.0,
        )
        self.assertEqual(int(keep.sum().item()), 8)
        self.assertEqual(filtered.shape, (4, 4))

        # 3DGS reconstruction + voxel merging + stop-gradient loss capping
        atlas3d.train()
        log_ds, conf_s, h_slices = atlas3d.predict_depth_teacher_forcing(
            views[:1],
            [torch.log(scene.depth_maps[0].clamp_min(1e-3))],
            [scene.valid_masks[0]],
        )
        cloud = atlas3d.reconstruct_gaussians_from_view(
            scene.rgb_images[0],
            h_slices[0],
            log_ds[0],
            conf_s[0],
            scene.cameras[0],
            scene.cam_to_worlds[0],
            merge_voxels=True,
        )
        reg_loss = atlas3d.gaussian_regularization_loss(cloud)
        reg_loss.backward()
        self.assertGreater(cloud.positions.shape[0], 0)

        # Direct test of stop_gradient_cap direction preservation & value bound
        x_param = torch.tensor(10.0, requires_grad=True)
        capped = stop_gradient_cap(x_param * 2.0, cap=5.0)
        self.assertAlmostEqual(float(capped.item()), 5.0, places=5)
        capped.backward()
        assert x_param.grad is not None
        self.assertGreater(float(x_param.grad.item()), 0.0)

        # Direct test of voxel merge opacity formula 1 - prod(1 - alpha_k)
        dup_cloud = GaussianCloud(
            positions=torch.tensor([[0.0, 0.0, 0.0], [0.00001, 0.0, 0.0], [1.0, 1.0, 1.0]]),
            scales=torch.full((3, 3), 0.01),
            log_scale_ratios=torch.zeros((3, 3)),
            quaternions=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3),
            opacities=torch.tensor([0.5, 0.4, 0.3]),
            colors=torch.full((3, 3), 0.5),
        )
        merged = merge_gaussians_in_voxels(dup_cloud, voxel_size=0.002)
        self.assertEqual(merged.positions.shape[0], 2)
        expected_opa = 1.0 - (1.0 - 0.5) * (1.0 - 0.4)
        self.assertAlmostEqual(float(merged.opacities[0].item()), expected_opa, places=4)

    def test_12_sgf_distillation_and_covisibility_lanes(self) -> None:
        """§F.2 & §F.4: Covisibility 5 lane orders and SGF 2-pass replay backward step."""
        torch.manual_seed(55)
        scene = generate_procedural_4d_world(num_views=6, height=32, width=32, seed=9)
        dfs_path = sample_covisibility_dfs_path(scene.covisibility, num_views=5)
        self.assertEqual(len(dfs_path), 5)

        for order_name in [
            "sequential",
            "reverse",
            "random_interpolation",
            "keyframes_fill_greedy",
            "keyframes_fill_time_sorted",
        ]:
            ordered = arrange_views_in_lane_order(range(6), scene.covisibility, order_name)
            self.assertEqual(sorted(ordered), [0, 1, 2, 3, 4, 5])

        cfg = AtlasConfig.atlas_dryrun_tiny(latent_channels=16)
        student = AtlasModel(cfg)
        teacher = copy.deepcopy(student)
        critic = copy.deepcopy(student)
        distiller = SelfGradientForcingDistiller(student, teacher, critic, num_consistency_steps=4)

        codec = PatchLatentCodec(3, 16, 16)
        txt = student.text_projector.encode_prompt_fallback(scene.caption, max_tokens=8)
        sample = scene_to_training_sample(scene, codec, txt)

        cond_views = sample.views[:2]
        queries = [
            TargetViewQuery((2, 2), v.timestamp, v.camera, v.cam_to_world) for v in sample.views[2:4]
        ]
        rec = distiller.student_rollout_with_exit(cond_views, queries, text_hidden=txt, exit_step=2)
        loss_sgf, metrics_sgf = distiller.student_replay_loss(cond_views, queries, rec, text_hidden=txt)
        loss_sgf.backward()
        self.assertIn("loss_dmd", metrics_sgf)
        self.assertIn("loss_adv_g", metrics_sgf)

    def test_13_packed_teacher_forcing_training_reduces_loss(self) -> None:
        """End-to-end verification that packed double-sequence teacher forcing converges on posed views."""
        torch.manual_seed(101)
        cfg = AtlasConfig.atlas_dryrun_tiny(latent_channels=16)
        model = AtlasModel(cfg)
        codec = PatchLatentCodec(3, 16, 16)
        scene = generate_procedural_4d_world(num_views=3, height=32, width=32, seed=3)
        txt = model.text_projector.encode_prompt_fallback(scene.caption, max_tokens=8)
        sample = scene_to_training_sample(scene, codec, txt, augment_scale=False)

        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.01)
        fixed_t = [torch.tensor([0.5, 0.5, 0.5])]

        initial_loss = None
        final_loss = None
        for step in range(12):
            opt.zero_grad()
            gen = torch.Generator().manual_seed(500)  # Fixed noise realization to verify pure optimization
            loss, _ = compute_packed_teacher_forcing_loss(
                model,
                [sample],
                cfg,
                apply_dropout=False,
                fixed_timesteps_list=fixed_t,
                generator=gen,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step == 0:
                initial_loss = float(loss.item())
            final_loss = float(loss.item())

        assert initial_loss is not None and final_loss is not None
        self.assertLess(final_loss, initial_loss * 0.65)

    def test_14_h20_presets_and_multiview_dataset_loader(self) -> None:
        """Verify H20/V100 presets preserve exact 128-dim head geometry and dataset loader works."""
        import json
        import tempfile
        from pathlib import Path
        import numpy as np
        from PIL import Image
        from atlas.dataset import AtlasMultiViewDataset

        for preset_name in ("atlas-v100-120m", "atlas-h20-medium", "atlas-h20-base"):
            cfg = AtlasConfig.from_preset(preset_name, latent_channels=16)
            self.assertEqual(cfg.head_dim, 128)
            self.assertEqual(cfg.rice_channels, 20)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq_dir = root / "sequences" / "seq_test_001"
            (seq_dir / "rgb").mkdir(parents=True)
            (seq_dir / "depth").mkdir(parents=True)
            n = 10
            for i in range(n):
                Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8)).save(seq_dir / "rgb" / f"{i:06d}.jpg")
                Image.fromarray(np.full((64, 64), 2000, dtype=np.uint16)).save(seq_dir / "depth" / f"{i:06d}.png")
            np.save(seq_dir / "poses.npy", np.repeat(np.eye(4, dtype=np.float32)[None], n, axis=0))
            np.save(seq_dir / "timestamps.npy", np.arange(n, dtype=np.float32) * 0.5)
            np.save(seq_dir / "covisibility.npy", np.ones((n, n), dtype=np.float32) * 0.4)
            (seq_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "name": "seq_test_001",
                        "num_frames": n,
                        "image_height": 64,
                        "image_width": 64,
                        "intrinsics": {"fx": 32.0, "fy": 32.0, "cx": 31.5, "cy": 31.5},
                        "has_depth": True,
                        "caption": "Test indoor room.",
                    }
                )
            )
            (root / "manifest.json").write_text(
                json.dumps(
                    {
                        "splits": {
                            "train": [{"name": "seq_test_001", "num_frames": n, "has_depth": True}],
                            "val": [{"name": "seq_test_001", "num_frames": n, "has_depth": True}],
                        }
                    }
                )
            )
            ds = AtlasMultiViewDataset(root, split="train", num_views=4, image_size=32, require_depth=True)
            item = ds[0]
            self.assertEqual(item["rgb_images"].shape, (4, 3, 32, 32))
            self.assertEqual(item["depth_maps"].shape, (4, 32, 32))
            self.assertEqual(item["cam_to_worlds"].shape, (4, 4, 4))
            self.assertAlmostEqual(float(item["intrinsics"][0].item()), 16.0, places=4)

    def test_15_ascend_910c_presets_and_npu_safe_sdpa_equivalence(self) -> None:
        """Verify Ascend 910C presets and exact numerical equivalence of NPU additive-bias SDPA."""
        from atlas.device import safe_sdpa, select_amp_dtype

        for preset_name in ("atlas-910c-medium", "atlas-910c-base"):
            cfg = AtlasConfig.from_preset(preset_name, latent_channels=16)
            self.assertEqual(cfg.head_dim, 128)
            self.assertEqual(cfg.rice_channels, 20)

        # Verify NPU AMP selection defaults to BF16 without GradScaler
        from types import SimpleNamespace

        amp_dt, use_scaler = select_amp_dtype(SimpleNamespace(type="npu"), "auto")  # type: ignore[arg-type]
        self.assertEqual(amp_dt, torch.bfloat16)
        self.assertFalse(use_scaler)

        # Verify NPU additive-mask SDPA matches boolean-mask SDPA within 1e-5
        torch.manual_seed(77)
        q = torch.randn(1, 4, 12, 128)
        k = torch.randn(1, 4, 20, 128)
        v = torch.randn(1, 4, 20, 128)
        bool_mask = torch.zeros((1, 1, 12, 20), dtype=torch.bool)
        for i in range(12):
            bool_mask[:, :, i, : 8 + i + 1] = True

        out_bool = safe_sdpa(q, k, v, attn_mask=bool_mask, scale=0.125, force_additive_mask=False)
        out_add = safe_sdpa(q, k, v, attn_mask=bool_mask, scale=0.125, force_additive_mask=True)
        self.assertTrue(torch.allclose(out_bool, out_add, atol=1e-5, rtol=1e-5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
