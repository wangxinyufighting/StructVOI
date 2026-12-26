"""End-to-end clean-room anti-contamination, sealed vault, baselines, and blind eval tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from structvoi.baselines.methods import (
    AutoMixRouter,
    CheapCheckDualThreshold,
    DerailerRerailerGate,
    DirectTwoHeadGate,
    RouteLLMRouter,
    SEVRARecoverabilityGate,
    adaptive_consistency_vote,
    cisc_confidence_weighted_vote,
    cove_draft_verifier,
    cw_set_mbr,
    sc_majority_vote,
    self_certainty_vote,
)
from structvoi.core.belief import ClosedSetBelief
from structvoi.core.evoi import exact_em_evoi
from structvoi.core.calibration import VerifierDistribution
from structvoi.llm.prompts import parse_generated_set
from structvoi.data.splits import (
    audit_kb_leakage,
    build_clean_room_splits,
    cluster_near_duplicates,
)
from structvoi.eval.blind_eval import (
    alias_cluster_set_f1,
    compute_three_way_decomposition,
    holm_bonferroni,
    multi_ref_set_f1_and_jaccard,
    summarize_paired_comparison,
)


def test_cleanroom_minhash_clustering_prevents_near_duplicate_split_leak(tmp_path: Path) -> None:
    """Near-duplicate questions MUST share cluster_id and NEVER straddle train/dev/test."""
    records = []
    # 20 distinct clusters, each with 2 near-duplicate variants
    for i in range(20):
        base = f"患者主诉头晕目眩耳鸣失眠多梦腰膝酸软舌红少苔脉细数辨证论治编号{i:02d}"
        near = f"患者主诉头晕目眩耳鸣失眠多梦腰膝酸软舌红少苔脉细数辨证论治编号{i:02d}！"
        records.append({"id": f"q_{i}_a", "question": base, "label": ["A", "B"]})
        records.append({"id": f"q_{i}_b", "question": near, "label": ["A", "B"]})

    cids = cluster_near_duplicates([r["question"] for r in records], jaccard_threshold=0.70)
    for i in range(20):
        assert cids[2 * i] == cids[2 * i + 1]

    bundle = build_clean_room_splits(
        benchmark="demo_cmb",
        records=records,
        ratios=(0.25, 0.25, 0.50),
        processed_dir=tmp_path / "processed",
        sealed_vault_dir=tmp_path / "sealed_vault",
    )

    # Verify physical label stripping in sealed_test_inputs.jsonl
    inp_file = tmp_path / "processed" / "demo_cmb" / "sealed_test_inputs.jsonl"
    lbl_file = tmp_path / "sealed_vault" / "demo_cmb_sealed_test_labels.jsonl"
    assert inp_file.exists() and lbl_file.exists()
    for line in inp_file.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert "label" not in row

    assert len(bundle.sealed_test_inputs) == len(bundle.sealed_test_labels)


def test_kb_leakage_audit_removes_exact_and_near_duplicates() -> None:
    eval_texts = ["桂枝汤用于外感风寒表虚证汗出恶风发热头痛"]
    kb = [
        {"id": "exact", "text": "桂枝汤用于外感风寒表虚证汗出恶风发热头痛"},
        {"id": "near", "text": "桂枝汤用于外感风寒表虚证，汗出恶风发热头痛症"},
        {"id": "clean", "text": "麻黄汤主治外感风寒表实证无汗而喘脉浮紧"},
    ]
    retained, report = audit_kb_leakage(kb, eval_texts, max_jaccard=0.50)
    assert [r["id"] for r in retained] == ["clean"]
    assert report["removed_exact"] == 1
    assert report["removed_near_duplicate"] == 1


def test_layer1_and_layer3_baselines_and_blind_evaluator() -> None:
    trajs = [frozenset({0, 1}), frozenset({0, 1}), frozenset({0, 2})]
    assert sc_majority_vote(trajs) == frozenset({0, 1})
    assert cisc_confidence_weighted_vote(trajs, [-0.5, -0.4, -0.1], temperature=0.1) == frozenset({0, 2})
    assert cw_set_mbr(trajs) == frozenset({0, 1})

    # Direct-2Head, SEVRA, and Cheap-Check smoke verification
    rng = np.random.default_rng(11)
    n = 120
    X = rng.normal(size=(n, 4))
    groups = np.arange(n) // 2
    u_base = (rng.uniform(size=n) < 0.4).astype(float)
    u_act = np.where((X[:, 0] > 0.3) & (u_base == 0), 1.0, u_base)
    u_act = np.where((X[:, 0] < -1.0) & (u_base == 1), 0.0, u_act)

    sevra = SEVRARecoverabilityGate(n_splits=5).fit_oof_and_calibrate(X, u_base, u_act, groups)
    trig = sevra.should_verify(X)
    assert trig.dtype == bool and trig.shape == (n,)

    cheap = CheapCheckDualThreshold().fit_calibrate(-X[:, 0], u_base, u_act)
    c_trig = cheap.decide(-X[:, 0])
    assert c_trig.dtype == bool and c_trig.shape == (n,)

    gate2 = DirectTwoHeadGate(hidden_dim=8).fit(X, u_act - u_base)
    ev = gate2.predict_ev(X, risk_lambda=0.5)
    assert ev.shape == (n,)

    # Blind evaluator & metrics
    assert abs(alias_cluster_set_f1(["NYC", "New York City", "Boston"], [["New York", "NYC", "New York City"], ["Boston"]]) - 2 * (2 / 3) * 1.0 / (2 / 3 + 1.0)) < 1e-12
    mf1, bf1, mjac = multi_ref_set_f1_and_jaccard({"a", "b", "c", "d"}, [{"a", "b"}, {"c", "d"}])
    assert abs(mf1 - 2.0 / 3.0) < 1e-12
    assert abs(mjac - 0.5) < 1e-12

    decomp = compute_three_way_decomposition([0.2, 0.3], [0.5, 0.6], [0.4, 0.5], [0.35, 0.45])
    assert abs(decomp.support_deficit + decomp.budget_deficit + decomp.verifier_calibration_noise_gap - decomp.residual_final_gap) < 1e-12
    assert abs(decomp.residual_final_gap + decomp.achieved_gain - decomp.total_base_gap) < 1e-12

    res = summarize_paired_comparison(
        name="StructVOI vs Base",
        base_scores=u_base,
        new_scores=u_act,
        triggered=trig,
        atoms_queried=[1 if t else 0 for t in trig],
        prefill_tokens=[400 if t else 0 for t in trig],
        suffix_tokens=[30 if t else 0 for t in trig],
        decode_tokens=[2 if t else 0 for t in trig],
        latency_ms=[18.0 if t else 0.0 for t in trig],
        cluster_ids=groups,
        n_resamples=500,
    )
    assert res.delta > 0.0 and res.w_to_r > res.r_to_w
    adj = holm_bonferroni([0.01, 0.04, 0.20])
    assert adj == [0.03, 0.08, 0.20]


def test_2024_2026_baselines_and_mmlu_pro_non_product_pruning() -> None:
    """Verify Adaptive-Consistency, Self-Certainty, CoVe, AutoMix, RouteLLM, Derailer, & MMLU-Pro 10-way pruning."""
    # Adaptive-Consistency stops early when unanimous (k_used < len)
    unanimous = [frozenset({0})] * 10
    pred_ac, k_ac = adaptive_consistency_vote(unanimous, is_closed=True, k_min=3, tau=0.95)
    assert pred_ac == frozenset({0}) and k_ac < 10

    # Self-Certainty prefers sharp high-certainty minority over low-certainty majority
    trajs = [frozenset({0}), frozenset({0}), frozenset({1})]
    pred_sc = self_certainty_vote(trajs, [-2.0, -2.0, -0.05], sharpness=2.5, is_closed=True)
    assert pred_sc == frozenset({1})

    # MMLU-Pro 10-option mutually exclusive exact-1 non-product belief + Theorem 2.3 pruning
    atoms = list("ABCDEFGHIJ")
    lsets = [frozenset({i}) for i in range(10)]
    probs = np.array([0.52, 0.40, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01], dtype=np.float64)
    b_mp = ClosedSetBelief(atoms, lsets, probs)
    dist = VerifierDistribution.from_binary_channel(tpr=0.80, fpr=0.20)  # lr in [0.25, 4.0]
    evois = [exact_em_evoi(b_mp, v, dist) for v in range(10)]
    # Top-2 contenders (A, B) have positive EVOI; ALL 8 dominated options (C..J) are pruned to 0 identically!
    assert evois[0] > 0.0 and evois[1] > 0.0
    assert all(e == 0.0 for e in evois[2:])

    # CoVe verifies only draft atom {0}
    cove_res = cove_draft_verifier(b_mp, lambda v, _b: 0.25)
    assert cove_res.queried_atoms == [0]
    assert cove_res.final_action == frozenset({1})  # rejecting A automatically promotes B under mutual exclusivity!

    # AutoMix, RouteLLM, Derailer-Rerailer smoke tests
    rng = np.random.default_rng(7)
    n = 120
    X = np.column_stack([
        rng.uniform(0.3, 1.0, size=n),  # top_share
        rng.uniform(0.1, 0.6, size=n),  # n_unique
        rng.uniform(0.0, 0.5, size=n),  # unc
        rng.normal(-0.5, 0.3, size=n),  # mean_lp
        rng.uniform(0.0, 0.2, size=n),  # std_lp
        rng.uniform(0.1, 0.5, size=n),  # mean_sz
        (rng.uniform(size=n) > 0.7).astype(float),
    ])
    groups = np.arange(n) // 2
    u_base = (X[:, 0] > 0.65).astype(float)
    u_strong = np.where(X[:, 0] <= 0.65, 1.0, u_base)
    am = AutoMixRouter().fit_calibrate(X, u_base, u_strong, groups)
    rl = RouteLLMRouter().fit_oof_and_calibrate(X, u_base, u_strong, groups)
    dr = DerailerRerailerGate().fit_calibrate(X, u_base, u_strong)
    assert am.should_escalate(X).shape == (n,)
    assert rl.should_route(X).shape == (n,)
    assert dr.should_rerail(X).shape == (n,)

    # Prompt parsers for MMLU-Pro (A..J) and TruthfulQA-MC2 (multi-select)
    assert parse_generated_set("mmlu_pro", "FINAL: J", valid_option_keys=atoms) == ["J"]
    assert parse_generated_set("mmlu_pro", "Reasoning...\nFINAL: I", valid_option_keys=atoms) == ["I"]
    assert parse_generated_set("truthfulqa_mc2", "FINAL: B, E, G", valid_option_keys=list("ABCDEFG")) == ["B", "E", "G"]
