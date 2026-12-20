import numpy as np, pytest, torch
from brats_core import components as C, refinement as R, losses as L, uncertainty as U, selective as S, inference as I
from brats_core.components import ComponentUnavailable

torch.manual_seed(0)
X = lambda b=1, s=32: torch.randn(b, 4, s, s, s)


def test_unet_shapes_and_patch_check():
    m = C.UNet3D(base=4); assert m(X()).shape == (1, 4, 32, 32, 32) and C.n_params(m) > 0
    C.check_patch((64, 64, 64))
    with pytest.raises(ValueError):
        C.check_patch((60, 64, 64))


@pytest.mark.parametrize("kind", ["C0", "C1", "C2", "C3", "C4"])
def test_context_modules(kind):
    ch = 4 * 2 ** 4
    ctx = C.build_context(kind, ch)
    m = C.UNet3D(base=4, context=ctx); out = m(X()); assert out.shape == (1, 4, 32, 32, 32) and torch.isfinite(out).all()
    out.mean().backward()
    if kind != "C0":
        assert any(p.grad is not None for p in ctx.parameters())


def test_c5_mamba_is_honest_when_unavailable():
    try:
        import mamba_ssm  # noqa
        pytest.skip("mamba_ssm present: C5 requires a CUDA runtime test (notebook TN1.2)")
    except Exception:
        with pytest.raises(ComponentUnavailable):
            C.build_context("C5", 64)


def test_param_matched_context():
    target = C.n_params(C.build_context("C2", 64, k=7)); m = C.param_matched_cnn_context(64, target)
    assert abs(C.n_params(m) - target) / target <= 0.05 and isinstance(m, C.C1Bottleneck)


def test_c4_token_guard():
    with pytest.raises(ComponentUnavailable):
        C.C4MHSA(8, heads=2, max_tokens=10)(torch.randn(1, 8, 4, 4, 4))


@pytest.mark.parametrize("kind", ["F0", "F1", "F2", "F3", "F4", "F5"])
def test_fusion_output_channels_fixed(kind):
    f = C.ModalityFusion(kind); y = f(X(2, 16)); assert y.shape == (2, 4, 16, 16, 16) and torch.isfinite(y).all()
    if kind != "F0":            # F0 is a parameter-free pass-through
        y.mean().backward()


def test_backbone_registry_honest():
    assert C.BACKBONES["B4"]["status"].startswith("external") and C.BACKBONES["B5"]["status"].startswith("external")
    for b in ("B4", "B5", "B6"):
        with pytest.raises(ComponentUnavailable):
            C.build_backbone(b)
    with pytest.raises(ComponentUnavailable):
        C.build_backbone("B2", context=C.C1ResConv(8))      # context injection not implemented for non-B1


def test_guidance_table_matches_design():
    assert R.GUIDANCE["M6"] == [2, 3] and R.GUIDANCE["M7"] == [1, 3] and R.GUIDANCE["M5"] == [0, 1] and R.GUIDANCE["M0"] == []


def test_refiner_zero_init_is_identity_and_backbone_gets_all_modalities():
    bb = C.UNet3D(base=4); seen = {}
    orig = bb.forward; bb.forward = lambda x: (seen.__setitem__("x", x.clone()), orig(x))[1]
    seg = R.RefinedSegmenter(bb, gate="boundary", guidance="M0")
    x = X(); out = seg(x)
    assert torch.allclose(out["final"], out["coarse"])                 # last conv zero-initialised
    assert torch.equal(seen["x"], x)                                   # backbone sees all 4 modalities even for M0
    assert seg.refiner.net[0].in_channels == 10


@pytest.mark.parametrize("gate", ["none", "boundary", "entropy", "boundary_entropy"])
def test_refiner_gates_and_training_step(gate):
    seg = R.RefinedSegmenter(C.UNet3D(base=4), fusion=C.ModalityFusion("F3"), gate=gate, guidance="M8", topk_frac=0.2 if gate == "entropy" else None)
    for p in seg.refiner.net[-1].parameters():
        torch.nn.init.normal_(p, std=0.05)
    x = X(); y = torch.randint(0, 4, (1, 32, 32, 32)); out = seg(x)
    loss = L.CEDiceLoss()(out["coarse"], y) + L.CEDiceLoss()(out["final"], y); loss.backward()
    assert torch.isfinite(loss) and out["gate"].shape == (1, 1, 32, 32, 32)
    if gate == "entropy":
        assert abs(out["gate"].mean().item() - 0.2) < 0.01 and set(out["gate"].unique().tolist()) <= {0.0, 1.0}
    assert not out["gate"].requires_grad
    # final differs from coarse only where gate>0
    diff = (out["final"] - out["coarse"]).abs().sum(1, keepdim=True)
    assert (diff[out["gate"] == 0] == 0).all()


def test_error_risk_gate_not_faked():
    seg = R.RefinedSegmenter(C.UNet3D(base=4), gate="error_risk")
    with pytest.raises(ComponentUnavailable):
        seg(X())


def test_gate_functions_do_not_take_ground_truth():
    import inspect
    assert "gt" not in inspect.signature(R.RefinedSegmenter.uncertainty_and_gate).parameters
    assert "target" not in inspect.signature(R.RefinedSegmenter.forward).parameters


def test_boundary_band_geometry():
    probs = torch.zeros(1, 4, 20, 20, 20); probs[:, 0] = 1; probs[0, 0, 5:15, 5:15, 5:15] = 0; probs[0, 3, 5:15, 5:15, 5:15] = 1
    band = R.predicted_boundary_band(probs, 1.5)[0, 0]
    assert band[5, 10, 10] == 1 and band[4, 10, 10] == 1 and band[10, 10, 10] == 0 and band[0, 0, 0] == 0
    wider = R.predicted_boundary_band(probs, 4.0).sum(); assert wider > band.sum()


def test_losses():
    y = torch.randint(0, 4, (2, 16, 16, 16)); lg = torch.randn(2, 4, 16, 16, 16, requires_grad=True)
    l1 = L.CEDiceLoss()(lg, y); l2 = L.CEDiceBoundaryLoss(0.1)(lg, y); l2.backward()
    assert torch.isfinite(l1) and torch.isfinite(l2) and lg.grad is not None
    perfect = torch.nn.functional.one_hot(y, 4).permute(0, 4, 1, 2, 3).float() * 30
    assert L.CEDiceLoss()(perfect, y) < 0.01
    assert (L.signed_distance(np.zeros((8, 8, 8), bool)) == 0).all() and (L.signed_distance(np.ones((8, 8, 8), bool)) == 0).all()
    m = np.zeros((10, 10, 10), bool); m[3:7, 3:7, 3:7] = True; sd = L.signed_distance(m); assert sd[5, 5, 5] < 0 < sd[0, 0, 0]


def test_uncertainty_maps_and_guards():
    p = torch.softmax(torch.randn(1, 4, 8, 8, 8), 1)
    e, m = U.entropy_uncertainty(p), U.margin_uncertainty(p); assert 0 <= e.min() and e.max() <= 1 + 1e-6 and 0 <= m.min() and m.max() <= 1
    onehot = torch.zeros(1, 4, 2, 2, 2); onehot[:, 0] = 1; assert U.entropy_uncertainty(onehot).max() < 1e-4
    uni = torch.full((1, 4, 2, 2, 2), .25); assert torch.allclose(U.entropy_uncertainty(uni), torch.ones(1, 2, 2, 2), atol=1e-5)
    with pytest.raises(PermissionError):
        U.ORACLE_error_map(np.zeros(3), np.ones(3))
    assert U.ORACLE_error_map(np.zeros(3), np.ones(3), allow_oracle=True).sum() == 3
    with pytest.raises(ComponentUnavailable):
        U.enable_mc_dropout(C.UNet3D(base=4, dropout=0.0))            # no trained dropout -> N/A, never faked


def test_mc_dropout_varies_and_restores_eval():
    m = C.UNet3D(base=4, dropout=0.3); x = X()
    mean, ent, mi = U.mc_dropout_probs(lambda z: m(z), x, m, n_samples=4)
    assert mean.shape == (1, 4, 32, 32, 32) and mi.max() > 0 and not m.training


def test_oof_guard():
    fold = {"a": 0, "b": 1}
    assert U.assert_oof(fold, {"a": {1, 2}, "b": {0, 2}}, ["a", "b"])
    with pytest.raises(RuntimeError):
        U.assert_oof(fold, {"a": {0, 2}, "b": {0, 2}}, ["a", "b"])


def test_selective_refinement_budget_and_bookkeeping():
    brain = np.zeros((64, 64, 64), bool); brain[8:56, 8:56, 8:56] = True
    cubes = S.brain_cubes(brain); assert 0 < len(cubes) <= 8
    sc = np.arange(len(cubes), dtype=float)
    sel = S.select_top_budget(sc, 0.25); assert len(sel) == max(int(round(0.25 * len(cubes))), 1) and sc[sel].min() >= np.sort(sc)[-len(sel)]
    r1 = S.select_top_budget(sc, 0.5, np.random.default_rng(1)); r2 = S.select_top_budget(sc, 0.5, np.random.default_rng(2)); assert len(r1) == len(r2)
    score = np.random.default_rng(0).random((64, 64, 64)); assert S.score_cubes(score, cubes, how="top10").min() >= S.score_cubes(score, cubes, how="mean").min()
    refiner = R.RefinerCNN(10)
    for p in refiner.parameters():
        torch.nn.init.normal_(p, std=0.1)
    z0 = torch.randn(1, 4, 64, 64, 64); inp = torch.randn(1, 10, 64, 64, 64); G = torch.ones(1, 1, 64, 64, 64)
    chosen = [cubes[i] for i in S.select_top_budget(sc, 0.25)]
    final, info = S.refine_selected(z0, inp, refiner, G, chosen)
    assert info["n_cubes_refined"] == len(chosen) and 0 < info["voxel_fraction_processed_with_halo"] < 1 and 0 <= info["voxel_change_rate"] <= 1
    unsel = torch.ones(64, 64, 64, dtype=torch.bool)
    for c in chosen:
        unsel[c[0]:c[0] + 32, c[1]:c[1] + 32, c[2]:c[2] + 32] = False
    assert torch.equal(final[0][:, unsel], z0[0][:, unsel])           # non-selected cubes untouched
    with pytest.raises(PermissionError):
        S.ORACLE_gain_scores(np.zeros((64,) * 3), np.zeros((64,) * 3), np.zeros((64,) * 3), cubes)


def test_sliding_window_reconstructs_known_labels():
    """A fake 'network' that copies a label channel into one-hot logits: blended sliding-window must reproduce labels exactly (checks tiling/blending/padding)."""
    rng = np.random.default_rng(0); lab = rng.integers(0, 4, (45, 37, 53))
    img = np.zeros((4, 45, 37, 53), np.float32); img[0] = lab
    def fwd(x):
        l = x[:, 0].round().long(); return torch.nn.functional.one_hot(l, 4).permute(0, 4, 1, 2, 3).float() * 10
    probs = I.sliding_window_probs(fwd, img, (32, 32, 32), overlap=0.5)
    assert probs.shape == (4, 45, 37, 53) and np.array_equal(probs.argmax(0).numpy(), lab)
    probs2 = I.sliding_window_probs(fwd, img[:, :20, :20, :20], (32, 32, 32)); assert probs2.shape == (4, 20, 20, 20)    # smaller than patch -> padded


def test_tta_flip_inverse_is_exact_and_variance_zero_for_equivariant_model():
    rng = np.random.default_rng(0); lab = rng.integers(0, 4, (36, 36, 36)); img = np.zeros((4, 36, 36, 36), np.float32); img[0] = lab
    fwd = lambda x: torch.nn.functional.one_hot(x[:, 0].round().long(), 4).permute(0, 4, 1, 2, 3).float() * 10
    mean, var = I.tta_flip_probs(fwd, img, (32, 32, 32))
    assert len(I.all_flips()) == 8 and np.array_equal(mean.argmax(0).numpy(), lab) and var.max() < 1e-8
