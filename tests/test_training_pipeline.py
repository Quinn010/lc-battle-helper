"""
End-to-end smoke test for the PyTorch training pipeline:
  1. Verifies default LCTransformerNet parameter count (~7-8M, Hog Clanker / Tactigon scale)
  2. Runs compact imitation warm-start -> PPO self-play -> saves checkpoint
  3. Loads checkpoint in NeuralEvaluator
  4. Runs live simultaneous-move analyze_position(..., evaluator=neural_eval)
"""

from __future__ import annotations

import sys
from pathlib import Path

import lc_sim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python"))

from lc_helper.evaluator import NeuralEvaluator
from lc_helper.protocol import BattleStateTracker
from lc_helper.search import analyze_position
from training.model import LCTransformerNet
from training.train_imitation import train_imitation
from training.train_ppo import train_ppo


def test_default_model_size_matches_hog_clanker_scale():
    m = LCTransformerNet()
    n_params = m.num_parameters()
    assert 6_000_000 <= n_params <= 10_000_000, f"Unexpected param count: {n_params:,}"


def test_imitation_to_ppo_to_neural_search_smoke(tmp_path: Path):
    imit_ckpt = tmp_path / "gen4lc_imit.pt"
    ppo_ckpt = tmp_path / "gen4lc.pt"

    train_imitation(
        fmt="gen4lc",
        n_envs=8,
        rollout_steps=4,
        epochs=2,
        compact=True,
        device_str="cpu",
        out_path=imit_ckpt,
        seed=1,
    )
    assert imit_ckpt.exists()

    train_ppo(
        fmt="gen4lc",
        n_envs=8,
        rollout_steps=4,
        updates=2,
        ppo_epochs=2,
        minibatch_size=16,
        save_every=1,
        eval_every=1,
        compact=True,
        init_ckpt=imit_ckpt,
        out_path=ppo_ckpt,
        device_str="cpu",
        use_amp=False,
        seed=2,
    )
    assert ppo_ckpt.exists()
    state_ckpt = tmp_path / "gen4lc.pt.train_state.pt"
    best_ckpt = tmp_path / "gen4lc_best.pt"
    assert state_ckpt.exists()
    assert best_ckpt.exists()

    # Resume from update 2 -> 4
    train_ppo(
        fmt="gen4lc",
        n_envs=8,
        rollout_steps=4,
        updates=4,
        ppo_epochs=2,
        minibatch_size=16,
        save_every=1,
        eval_every=1,
        resume=True,
        compact=True,
        init_ckpt=imit_ckpt,
        out_path=ppo_ckpt,
        device_str="cpu",
        use_amp=False,
        seed=3,
    )
    # Load into NeuralEvaluator and verify metadata updated to 4
    ne = NeuralEvaluator("gen4lc", ppo_ckpt, device="cpu")
    assert ne.meta.get("updates") == 4

    tr = BattleStateTracker("gen4lc", "p1")
    tr.apply_request({
        "active": [{"moves": [{"move": "Earthquake", "pp": 16}, {"move": "Aerial Ace", "pp": 32}]}],
        "side": {
            "id": "p1",
            "pokemon": [{
                "details": "Gligar, L5",
                "condition": "23/23",
                "active": True,
                "stats": {"atk": 17, "def": 17, "spa": 9, "spd": 13, "spe": 19},
                "moves": ["earthquake", "aerialace"],
                "item": "oranberry",
                "ability": "hypercutter",
            }],
        },
    })
    tr.sync_log([
        "|gen|4",
        "|tier|[Gen 4] LC",
        "|start",
        "|switch|p1a: Gligar|Gligar, L5|23/23",
        "|switch|p2a: Machop|Machop, L5|100/100",
        "|turn|1",
    ])
    res = analyze_position(tr, n_worlds=4, rollouts_per_world=1, evaluator=ne, deepen=False)
    assert res["engine_mode"] == "neural+search"
    assert len(res["actions"]) >= 2
    assert 0.0 <= res["win_pct"] <= 100.0


def test_colab_notebook_valid_json_and_python():
    import ast
    import json

    nb_path = ROOT / "notebooks" / "train_colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"].get("accelerator") == "GPU"
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    for idx, cell in enumerate(code_cells):
        raw_lines = cell["source"]
        py_lines = []
        skip_cont = False
        for line in raw_lines:
            stripped = line.lstrip()
            if skip_cont:
                skip_cont = stripped.rstrip().endswith("\\")
                continue
            if stripped.startswith(("!", "%")):
                indent = line[: len(line) - len(stripped)]
                py_lines.append(f"{indent}pass\n")
                skip_cont = stripped.rstrip().endswith("\\")
                continue
            py_lines.append(line)
        src = "".join(py_lines)
        if src.strip():
            ast.parse(src, filename=f"colab_cell_{idx}.py")


def test_observe_bytes_exact_and_faster():
    import time
    import numpy as np
    from training.teams import load_team_pool

    dex = lc_sim.Dex(str(ROOT / "data" / "dex" / "gen4.json"))
    train_teams, _ = load_team_pool("gen4lc")
    n_envs = 128
    env = lc_sim.VecSelfPlayEnv(dex, train_teams, n_envs=n_envs, seed=7)

    # Bit-for-bit parity check (side 0 and side 1)
    tok_l0, id_l0, gf_l0, m_l0 = env.observe(side=0, hidden=True)
    tok_l1, id_l1, gf_l1, m_l1 = env.observe(side=1, hidden=True)
    raw0, raw1 = env.observe_both_bytes(hidden=True)
    raw0_single = env.observe_bytes(side=0, hidden=True)

    for raw, tl, il, gl, ml in [
        (raw0, tok_l0, id_l0, gf_l0, m_l0),
        (raw0_single, tok_l0, id_l0, gf_l0, m_l0),
        (raw1, tok_l1, id_l1, gf_l1, m_l1),
    ]:
        assert np.array_equal(np.frombuffer(raw[0], dtype=np.float32), np.asarray(tl, dtype=np.float32))
        assert np.array_equal(np.frombuffer(raw[1], dtype=np.int32), np.asarray(il, dtype=np.int32))
        assert np.array_equal(np.frombuffer(raw[2], dtype=np.float32), np.asarray(gl, dtype=np.float32))
        assert np.array_equal(np.frombuffer(raw[3], dtype=np.bool_), np.asarray(ml, dtype=np.bool_))

    # Speedup check
    iters = 5
    t0 = time.perf_counter()
    for _ in range(iters):
        env.observe(side=0, hidden=True)
    dt_list = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(iters):
        env.observe_bytes(side=0, hidden=True)
    dt_bytes = time.perf_counter() - t1
    print(f"\n[bench] observe list={dt_list*1000:.1f}ms vs observe_bytes={dt_bytes*1000:.1f}ms ({dt_list/max(dt_bytes,1e-6):.1f}x faster)")
    assert dt_bytes < dt_list

    # Verify & benchmark fused step_and_observe_both_bytes (N=1024, 32 steps)
    env_big = lc_sim.VecSelfPlayEnv(dex, train_teams, n_envs=1024, seed=42)
    a0 = [0] * 1024
    a1 = [0] * 1024
    t2 = time.perf_counter()
    for _ in range(32):
        rew, luck, done, fin, r0, r1 = env_big.step_and_observe_both_bytes(a0, a1, auto_reset=True, hidden=True)
    dt_fused = time.perf_counter() - t2
    assert len(rew) == 1024 and len(luck) == 1024 and len(done) == 1024
    assert isinstance(fin, int)
    assert len(r0[0]) == 1024 * lc_sim.N_TOKENS * lc_sim.TOKEN_DIM * 4
    assert len(r1[1]) == 1024 * lc_sim.N_TOKENS * lc_sim.N_IDS_PER_TOKEN * 4
    print(f"[bench] 32x fused step_and_observe_both_bytes v1 (N=1024): {dt_fused*1000:.1f}ms ({dt_fused/32*1000:.2f} ms/step)")

    # Verify & benchmark fused step_and_observe_both_ex_bytes v2 (N=1024, 32 steps)
    t3 = time.perf_counter()
    for _ in range(32):
        rew2, luck2, done2, fin2, fhps2, pact2, ex0, ex1 = env_big.step_and_observe_both_ex_bytes(
            a0, a1, auto_reset=True, hidden=True, obs_v0=2, obs_v1=2
        )
    dt_v2 = time.perf_counter() - t3
    assert len(fhps2) == 1024 * 12 * 4
    assert len(pact2) == 1024 * 2
    assert len(ex0[4]) == 1024 * lc_sim.PAIR_LEN * 4
    assert len(ex1[4]) == 1024 * lc_sim.PAIR_LEN * 4
    print(f"[bench] 32x fused step_and_observe_both_ex_bytes v2 (N=1024): {dt_v2*1000:.1f}ms ({dt_v2/32*1000:.2f} ms/step)")

    # Verify Rust 1-ply search benchmark bot latency (64 envs)
    env_s = lc_sim.VecSelfPlayEnv(dex, train_teams, n_envs=64, seed=99)
    ts = time.perf_counter()
    sa = env_s.search_actions(side=1, seed=123)
    dt_s = (time.perf_counter() - ts) * 1000.0
    assert len(sa) == 64
    print(f"[bench] 64x Rust 1-ply search_actions: {dt_s:.1f}ms")


def test_v2_model_size_and_fog_of_war():
    import numpy as np
    from training.teams import load_team_pool

    m_v2 = LCTransformerNet(**LCTransformerNet.v2_kwargs())
    n_params = m_v2.num_parameters()
    print(f"\n[arch] LCTransformerNet v2 params: {n_params:,}")
    assert 3_500_000 <= n_params <= 4_800_000, f"Unexpected v2 param count: {n_params:,}"

    dex = lc_sim.Dex(str(ROOT / "data" / "dex" / "gen4.json"))
    train_teams, _ = load_team_pool("gen4lc")
    b = lc_sim.Battle(dex, train_teams[0], train_teams[1])
    # Only active slot (0) is revealed on side 1; slots 1..5 are unrevealed!
    tok_h, _id_h, _gf_h, _m_h, pf_h = b.encode_v2(side=0, hidden=True)
    tok_arr = np.asarray(tok_h, dtype=np.float32).reshape(lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
    pf_arr = np.asarray(pf_h, dtype=np.float32).reshape(6, 6, lc_sim.PAIR_DIM)

    # Revealed active foe (j=0) must have alive_and_visible == 1.0 on active move tokens
    assert any(tok_arr[12 + m, 18 + 0 * 4 + 3] == 1.0 for m in range(4))
    # Unrevealed bench foes (j=1..5) must be strictly 0.0 in BOTH active-vs-all-6 and pair_feats
    for j in range(1, 6):
        assert np.all(tok_arr[12:16, 18 + j * 4 : 18 + (j + 1) * 4] == 0.0), f"Fog leak in move token for j={j}"
        assert np.all(pf_arr[:, j, :] == 0.0), f"Fog leak in pair_feats for j={j}"

    # When hidden=False, unrevealed foes become visible
    tok_o, _, _, _, pf_o = b.encode_v2(side=0, hidden=False)
    tok_o_arr = np.asarray(tok_o, dtype=np.float32).reshape(lc_sim.N_TOKENS, lc_sim.TOKEN_DIM)
    assert any(tok_o_arr[12 + m, 18 + 1 * 4 + 3] == 1.0 for m in range(4))
    assert np.any(np.asarray(pf_o, dtype=np.float32) != 0.0)


def test_v1_resume_lr_revival_and_search_benchmark(tmp_path: Path):
    import torch

    imit_v1 = tmp_path / "gen4lc_v1_imit.pt"
    ppo_v1 = tmp_path / "gen4lc_v1.pt"
    state_v1 = tmp_path / "gen4lc_v1.pt.train_state.pt"

    train_imitation(fmt="gen4lc", n_envs=8, rollout_steps=4, epochs=1, compact=True, arch="v1", out_path=imit_v1, device_str="cpu", use_amp=False, seed=10)
    train_ppo(
        fmt="gen4lc", n_envs=8, rollout_steps=4, updates=2, ppo_epochs=1, minibatch_size=16,
        save_every=1, eval_every=1, eval_games=4, eval_search_games=4,
        compact=True, arch="v1", optimizer_name="adamw", init_ckpt=imit_v1, out_path=ppo_v1,
        device_str="cpu", use_amp=False, seed=11,
    )
    # Artificially decay LR to simulate the 1.17e-6 freeze
    st = torch.load(state_v1, map_location="cpu", weights_only=False)
    for pg in st["opt_state"]["param_groups"]:
        pg["lr"] = 1.17e-6
    torch.save(st, state_v1)

    train_ppo(
        fmt="gen4lc", n_envs=8, rollout_steps=4, updates=3, ppo_epochs=1, minibatch_size=16,
        min_lr=2.0e-5, override_lr=0.0, save_every=1, eval_every=1, eval_games=4, eval_search_games=4,
        resume=True, compact=True, arch="v1", init_ckpt=imit_v1, out_path=ppo_v1,
        device_str="cpu", use_amp=False, seed=12,
    )
    st_after = torch.load(state_v1, map_location="cpu", weights_only=False)
    assert st_after["opt_state"]["param_groups"][0]["lr"] >= 2.0e-5 - 1e-12
    assert any("search_wr" in h for h in st_after["history"])


def test_v2_distill_from_v1_and_muon_sparring_smoke(tmp_path: Path):
    import torch

    v1_teacher = tmp_path / "gen4lc_v1_teacher.pt"
    v2_imit = tmp_path / "gen4lc_v2_imit.pt"
    v2_ppo = tmp_path / "gen4lc_v2.pt"
    v2_state = tmp_path / "gen4lc_v2.pt.train_state.pt"

    # Build compact v1 teacher
    train_imitation(fmt="gen4lc", n_envs=8, rollout_steps=4, epochs=1, compact=True, arch="v1", out_path=v1_teacher, device_str="cpu", use_amp=False, seed=21)
    # Distill v1 -> v2
    train_imitation(
        fmt="gen4lc", n_envs=8, rollout_steps=6, epochs=2, compact=True, arch="v2",
        teacher_ckpt=v1_teacher, out_path=v2_imit, device_str="cpu", use_amp=False, seed=22,
    )
    ne_imit = NeuralEvaluator("gen4lc", v2_imit, device="cpu")
    assert ne_imit.obs_version == 2
    assert ne_imit.meta.get("stage") == "distill"

    # Run v2 PPO with Muon, GAE lambda=0.80, aux_fate, and mixed v2 vs v1 sparring + vs_v1 eval
    train_ppo(
        fmt="gen4lc", n_envs=8, rollout_steps=6, updates=2, ppo_epochs=1, minibatch_size=16,
        gae_lambda=0.80, save_every=1, eval_every=1, eval_games=4, eval_search_games=4,
        compact=True, arch="v2", optimizer_name="muon",
        init_ckpt=v2_imit, sparring_ckpt=v1_teacher, out_path=v2_ppo,
        device_str="cpu", use_amp=False, seed=23,
    )
    st = torch.load(v2_state, map_location="cpu", weights_only=False)
    assert st["optimizer_name"] == "muon"
    assert any("vs_v1" in h for h in st["history"])
    assert any("search_wr" in h for h in st["history"])

    # Load v2 checkpoint into NeuralEvaluator and run live CRN play-out search
    ne = NeuralEvaluator("gen4lc", v2_ppo, device="cpu")
    assert ne.obs_version == 2
    tr = BattleStateTracker("gen4lc", "p1")
    tr.apply_request({
        "active": [{"moves": [{"move": "Earthquake", "pp": 16}, {"move": "Aerial Ace", "pp": 32}]}],
        "side": {
            "id": "p1",
            "pokemon": [{
                "details": "Gligar, L5",
                "condition": "23/23",
                "active": True,
                "stats": {"atk": 17, "def": 17, "spa": 9, "spd": 13, "spe": 19},
                "moves": ["earthquake", "aerialace"],
                "item": "oranberry",
                "ability": "hypercutter",
            }],
        },
    })
    tr.sync_log([
        "|gen|4",
        "|tier|[Gen 4] LC",
        "|start",
        "|switch|p1a: Gligar|Gligar, L5|23/23",
        "|switch|p2a: Machop|Machop, L5|100/100",
        "|turn|1",
    ])
    res = analyze_position(tr, n_worlds=3, rollouts_per_world=1, evaluator=ne, deepen=True, playout_depth=4, playout_futures=4)
    assert res["engine_mode"] == "neural+search"
    assert len(res["actions"]) >= 2
    assert res["actions"][0]["playout_win_pct"] is not None


def test_v3_model_changclef_scale():
    m_v3 = LCTransformerNet(**LCTransformerNet.v3_kwargs())
    n_v3 = m_v3.num_parameters()
    print(f"\n[arch] LCTransformerNet v3 params: {n_v3:,}")
    assert 3_600_000 <= n_v3 <= 4_600_000, f"Unexpected v3 param count: {n_v3:,}"

    m_h = LCTransformerNet(**LCTransformerNet.human_opp_kwargs())
    n_h = m_h.num_parameters()
    print(f"[arch] HumanOpp model params: {n_h:,}")
    assert 500_000 <= n_h <= 1_500_000, f"Unexpected human_opp param count: {n_h:,}"


def test_v3_full_pipeline_distill_vine_muon_human_opp_swa_and_resume(tmp_path: Path):
    import torch
    sys.path.insert(0, str(ROOT / "scripts"))
    from average_checkpoints import average_checkpoints
    from train_human_model import train_human_model

    v2_teacher = tmp_path / "gen4lc_v2_teacher.pt"
    human_ckpt = tmp_path / "gen4lc_human_opp.pt"
    v3_imit = tmp_path / "gen4lc_v3_imit.pt"
    v3_ppo = tmp_path / "gen4lc_v3.pt"
    v3_swa = tmp_path / "gen4lc_v3_swa.pt"
    v3_merged = tmp_path / "gen4lc_v3_merged.pt"
    v3_state = tmp_path / "gen4lc_v3.pt.train_state.pt"

    # 1. Build compact v2 teacher & synthetic Human Tournament Opponent Model
    train_imitation(fmt="gen4lc", n_envs=8, rollout_steps=4, epochs=1, compact=True, arch="v2", out_path=v2_teacher, device_str="cpu", use_amp=False, seed=31)
    train_human_model(fmt="gen4lc", urls_json=tmp_path / "none.json", out_path=human_ckpt, epochs=2, batch_size=16, device_str="cpu", compact=True, synthetic_fallback=True, seed=32)
    assert human_ckpt.exists()

    # 2. Distill v2 -> v3
    train_imitation(fmt="gen4lc", n_envs=8, rollout_steps=6, epochs=2, compact=True, arch="v3", teacher_ckpt=v2_teacher, out_path=v3_imit, device_str="cpu", use_amp=False, seed=33)
    ne_imit = NeuralEvaluator("gen4lc", v3_imit, device="cpu", human_opp_ckpt=human_ckpt)
    assert ne_imit.arch_version == 3 and ne_imit.obs_version == 3 and ne_imit.has_human_opp

    # 3. Train v3 PPO with Vine K=4, Muon, cosine LR, kl_coef=0.0, curriculum, HumanOpp, search opp, and SWA
    train_ppo(
        fmt="gen4lc", n_envs=8, rollout_steps=6, updates=2, ppo_epochs=1, minibatch_size=16,
        gae_lambda=0.80, kl_coef=0.0, lr_schedule="cosine", vine_k=4, curriculum_prob=0.25,
        search_opp_prob=0.1, swa_start_frac=0.5, save_every=1, eval_every=1,
        eval_games=4, eval_search_games=4, compact=True, arch="v3", optimizer_name="muon",
        init_ckpt=v3_imit, sparring_ckpt=v2_teacher, human_opp_ckpt=human_ckpt,
        out_path=v3_ppo, device_str="cpu", use_amp=False, seed=34,
    )
    assert v3_swa.exists()
    st = torch.load(v3_state, map_location="cpu", weights_only=False)
    assert "best_score" in st and st["swa_count"] >= 1
    assert any("vs_human" in h for h in st["history"])
    assert any("vs_v2" in h for h in st["history"])

    # 4. Resume verifies best_score persistence & continues cleanly
    train_ppo(
        fmt="gen4lc", n_envs=8, rollout_steps=6, updates=3, ppo_epochs=1, minibatch_size=16,
        search_opp_prob=1.0,
        resume=True, save_every=1, eval_every=1, eval_games=4, eval_search_games=4,
        compact=True, arch="v3", optimizer_name="muon",
        init_ckpt=v3_imit, sparring_ckpt=v2_teacher, human_opp_ckpt=human_ckpt,
        out_path=v3_ppo, device_str="cpu", use_amp=False, seed=35,
    )
    st2 = torch.load(v3_state, map_location="cpu", weights_only=False)
    assert st2["upd"] == 3 and st2["swa_count"] >= 2

    # 5. DiLoCo weight averaging across final & SWA checkpoints
    average_checkpoints([v3_ppo, v3_swa], v3_merged, weights=[0.5, 0.5])
    assert v3_merged.exists()

    # 6. Live search with v3 + HumanOpp model active on every play-out ply
    ne = NeuralEvaluator("gen4lc", v3_merged, device="cpu", human_opp_ckpt=human_ckpt)
    assert "NN v3 + CRN + HumanOpp" == ne.summary()
    tr = BattleStateTracker("gen4lc", "p1")
    tr.apply_request({
        "active": [{"moves": [{"move": "Earthquake", "pp": 16}, {"move": "Aerial Ace", "pp": 32}]}],
        "side": {
            "id": "p1",
            "pokemon": [{
                "details": "Gligar, L5",
                "condition": "23/23",
                "active": True,
                "stats": {"atk": 17, "def": 17, "spa": 9, "spd": 13, "spe": 19},
                "moves": ["earthquake", "aerialace"],
                "item": "oranberry",
                "ability": "hypercutter",
            }],
        },
    })
    tr.sync_log([
        "|gen|4",
        "|tier|[Gen 4] LC",
        "|start",
        "|switch|p1a: Gligar|Gligar, L5|23/23",
        "|switch|p2a: Machop|Machop, L5|100/100",
        "|turn|1",
    ])
    res = analyze_position(tr, n_worlds=3, rollouts_per_world=1, evaluator=ne, deepen=True, playout_depth=4, playout_futures=4)
    assert res["arch_version"] == 3
    assert "human" in res["opp_model_weights"]
    assert res["actions"][0]["playout_win_pct"] is not None


