"""Offline kernel accuracy, bit-exact switch-off, tiling invariance, and zero-sync NoSync tests."""
from __future__ import annotations

import types
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

import fake_triton
from rld_magi2_turbo.kernels import moe_runtime as v2
from rld_magi2_turbo.kernels import ops as v1
from rld_magi2_turbo.kernels import step_dispatch as v3

GIB = 1024**3
H4 = 1 - 2 * torch.eye(4).flip(1)
H256 = torch.kron(torch.kron(H4, H4), torch.kron(H4, H4)) / 16


def rel_err(x: torch.Tensor, y: torch.Tensor) -> float:
    return float((x.double() - y.double()).norm() / y.double().norm().clamp(min=1e-300))


class NoSync(TorchDispatchMode):
    """Fails on any PyTorch op that copies a device scalar to CPU or uses data-dependent output shape."""

    BAD = ("_local_scalar_dense", "nonzero", "bincount", "masked_select", "unique", "is_nonzero", "equal", "_to_copy")

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        name = func.name().split("::")[1].split(".")[0]
        kwargs = kwargs or {}
        if name in self.BAD and not (name == "_to_copy" and kwargs.get("device") in (None, args[0].device)):
            raise AssertionError(f"forbidden CPU-GPU synchronization op: {name}")
        return func(*args, **kwargs)


class PeakBytes(TorchDispatchMode):
    """Tracks live allocation peak in bytes on meta tensors."""

    def __init__(self):
        super().__init__()
        self.live: dict[int, int] = {}
        self.now = 0
        self.peak = 0

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        known = {t.untyped_storage()._cdata for t in tree_flatten((args, kwargs))[0] if isinstance(t, torch.Tensor)}
        out = func(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor):
                st = t.untyped_storage()
                if st._cdata not in known and st._cdata not in self.live:
                    size = st.nbytes()
                    self.live[st._cdata] = size
                    self.now += size
                    self.peak = max(self.peak, self.now)
                    weakref.finalize(st, self._drop, st._cdata)
        return out

    def _drop(self, key: int) -> None:
        self.now -= self.live.pop(key, 0)


def _make_qtip_bank(experts: int, rows: int, cols: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randint(0, 256, (experts, rows, cols // 4), dtype=torch.uint8, generator=g),
        (0.5 + 0.5 * torch.rand(experts, rows, cols // 64, generator=g)).to(torch.float8_e4m3fn),
        (0.7 + 0.6 * torch.rand(experts, rows, generator=g)) / cols**0.5,
    )


def _decode_qtip_fp64(q, sr, sc, lut):
    q_l = q.long()
    codes = torch.stack([q_l & 15, q_l >> 4], -1).flatten(-2)
    pad = torch.nn.functional.pad(codes, (2, 0))
    state = ((pad[..., :-2] & 3) << 8) | (pad[..., 1:-1] << 4) | codes
    w = lut.double()[state].flatten(-2)
    return w * sr.double().repeat_interleave(64, -1) * sc.double()[..., None]


@pytest.fixture(scope="module")
def synth_head():
    torch.manual_seed(11)
    lut = torch.randn(1024, 2)
    up = _make_qtip_bank(2, 4096, 512, 1)
    down = _make_qtip_bank(2, 512, 2048, 2)
    s, k = 32, 2
    x = torch.randn(s, 1, 512)
    spiky = x * (1 + 19 * (torch.rand_like(x) < 0.01))
    probs = torch.rand(1, s, k)
    probs = probs / probs.sum(-1, keepdim=True) * 5.16
    ids = torch.stack([torch.randperm(2) for _ in range(s)])[None]
    wu, wd = _decode_qtip_fp64(*up, lut), _decode_qtip_fp64(*down, lut)
    return types.SimpleNamespace(
        lut=lut,
        up=up,
        down=down,
        probs=probs,
        ids=ids,
        wu=wu,
        wd=wd,
        x={"gaussian": x.bfloat16(), "outliers_20x": spiky.bfloat16()},
    )


def _exact_head_fp64(h, x):
    H = H256.double()
    rot = lambda t: (t.view(-1, t.shape[-1] // 256, 256) @ H).reshape(t.shape)
    y = rot(x[:, 0].double())
    out = torch.zeros(x.shape[0], 512, dtype=torch.float64)
    for e in range(2):
        gu = y @ h.wu[e].t()
        g, u = gu[:, :2048].clamp(max=7), gu[:, 2048:].clamp(-7, 7)
        hid = g * torch.sigmoid(1.702 * g) * (u + 1)
        o = rot(hid) @ h.wd[e].t()
        w = (h.probs[0] * (h.ids[0] == e)).sum(-1).double()
        out += o * w[:, None]
    return out


# ---------------------------------------------------------------------------
# Bit-exact toggle-off & elementwise fused kernels
# ---------------------------------------------------------------------------


def test_toggles_off_delegate_bit_identically(clean_env):
    clean_env.setenv("RLD_MAGI2_FUSED", "0")
    clean_env.setenv("RLD_MAGI2_V2", "0")
    clean_env.setenv("RLD_MAGI2_W3", "0")
    x = torch.randn(16, 512).bfloat16()
    called = []
    orig = lambda self_m, inp, sizes: called.append(1) or inp * 2.0
    dummy = types.SimpleNamespace(out_dtype=None, weight=torch.ones(512), num_modality=1, eps=1e-6)
    out = v1.norm_forward(orig, dummy, x, [16])
    assert called == [1] and torch.equal(out, x * 2.0)

    # swiglu_rotate falls back bit-identically when RLD_MAGI2_FUSED=0
    pair = torch.randn(8, 512).bfloat16()
    sw = lambda p: p[:, :256] * 0.5
    rot = lambda t, sz: t + 1.0
    assert torch.equal(v1.swiglu_rotate(pair, 256, sw, rot), rot(sw(pair), 256))


def test_fused_elementwise_kernels_match_reference():
    torch.manual_seed(3)
    # 1. RMSNorm
    x = torch.randn(24, 512).bfloat16()
    w = (0.8 + 0.4 * torch.rand(512)).float()
    out = torch.empty_like(x)
    assert v1.rms_norm_2d(x, w, 1e-6, out)
    ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w).bfloat16()
    assert rel_err(out, ref) < 1e-4

    # 2. Sinkhorn 4x4
    logits = torch.randn(40, 4, 4)
    sh_out = torch.empty(40, 4, 4, dtype=torch.bfloat16)
    assert v1.sinkhorn(logits, 20, 1e-6, sh_out)
    m = torch.softmax(logits, dim=-1) + 1e-6
    for _ in range(20):
        m = m / (m.sum(dim=-2, keepdim=True) + 1e-6)
        m = m / (m.sum(dim=-1, keepdim=True) + 1e-6)
    assert rel_err(sh_out, m.bfloat16()) < 1e-4

    # 3. mHC mix4 & post4
    s = torch.randn(16, 4, 512).bfloat16()
    pre = torch.randn(16, 4)
    mixed = torch.empty(16, 512, dtype=torch.bfloat16)
    assert v1._launch("mhc_mix4_kernel", (16, 2), torch.device("cpu"), s, pre, mixed, C=512, BLOCK=256)
    ref_mix = (torch.sigmoid(pre).bfloat16().float()[..., None] * s.float()).sum(dim=1).bfloat16()
    assert rel_err(mixed, ref_mix) < 1e-4

    o = torch.randn(16, 512).bfloat16()
    h_post = (2 * torch.sigmoid(torch.randn(16, 4))).bfloat16()
    h_res = sh_out[:16].contiguous()
    s_ref = (torch.einsum("bij,bjc->bic", h_res.float(), s.float()) + h_post.float()[..., None] * o.float()[:, None]).bfloat16()
    s_fused = v1.hyper_post(lambda *a, **k: None, s.clone(), o, h_post, h_res)
    assert rel_err(s_fused, s_ref) < 1e-4

    # 4. SwiGLU7 + ConvRot 256
    pair = (torch.randn(12, 1024) * 3).bfloat16()
    sw_ref = lambda p: (
        p[:, :512].float().clamp(max=7.0)
        * torch.sigmoid(1.702 * p[:, :512].float().clamp(max=7.0))
        * (p[:, 512:].float().clamp(-7.0, 7.0) + 1.0)
    ).bfloat16()
    rot_ref = lambda t, sz: (t.float().view(-1, 2, 256) @ H256).reshape(t.shape).bfloat16()
    fused_sr = v1.swiglu_rotate(pair, 256, sw_ref, rot_ref)
    assert rel_err(fused_sr, rot_ref(sw_ref(pair), 256)) < 1e-4

    # 5. HeadSum gather reduction
    tokens, k = 24, 6
    order = torch.randperm(tokens * k)
    wts = torch.rand(tokens * k)
    rows = torch.randn(tokens * k, 256).bfloat16()
    hs = v1.HeadSum(tokens, 256, k, order, torch.bfloat16)
    slot = hs.slot(0, tokens * k)
    slot.copy_(rows)
    hs.add(0, slot, order // k, wts)
    dst = torch.zeros(tokens, 4, 256, dtype=torch.bfloat16)
    hs.finish(dst, 2, wts)
    ref_sum = torch.zeros(tokens, 256)
    ref_sum.index_add_(0, order // k, rows.float() * wts[:, None])
    assert rel_err(dst[:, 2], ref_sum.bfloat16()) < 1e-4
    assert not dst[:, :2].any() and not dst[:, 3:].any()


# ---------------------------------------------------------------------------
# Routing Plan, MoE formats (int8 / int8r / nvfp4), and SM120 defaults
# ---------------------------------------------------------------------------


def test_sm120_optimal_tiling_defaults():
    assert v3.UP_BM == {"int8": 32, "int8r": 32, "nvfp4": 32}
    assert v3.DOWN_BM == 64


def test_e2m1_code_nearest_level():
    v = torch.cat([torch.linspace(-7, 7, 2001), torch.tensor([0.0, 1.75, 3.5, 5.0])])
    got = fake_triton.E2M1[v3.K._e2m1(v).long()]
    levels = fake_triton.E2M1.unique()
    best = (v.clamp(-6, 6)[:, None] - levels).abs().amin(1)
    assert torch.allclose((v.clamp(-6, 6) - got).abs(), best)


@pytest.mark.parametrize("bm", [32, 64])
@pytest.mark.parametrize("k", [4, 6, 8])
def test_plan_covers_every_routed_row_exactly_once(bm, k):
    H, S, E = 3, 400, 32
    g = torch.Generator().manual_seed(0)
    p = torch.rand(H, 1, E, generator=g) ** 6
    p[:, :, 3] = 0
    ids = torch.multinomial(p.expand(H, S, E).reshape(-1, E), k, generator=g).view(H, S, k)
    probs = torch.rand(H, S, k, generator=g)
    plan = v2.Plan(ids, probs, E)
    for h in range(H):
        order = torch.argsort(ids[h].flatten(), stable=True)
        assert torch.equal(plan.tokens[h].long(), order // k)
        assert torch.equal(plan.weights[h], probs[h].flatten()[order])
        assert torch.equal(order[plan.inverse[h].long()], torch.arange(S * k))
        assert torch.equal(plan.offsets[h].diff(), torch.bincount(ids[h].flatten(), minlength=E))
    expert_of = ids.reshape(H, -1).sort(dim=1).values
    seen = torch.zeros(H, S * k, dtype=torch.int)
    for e0 in range(0, E, 16):
        table = plan.tiles(e0, e0 + 16, 0, S * k, bm)
        for h in range(H):
            for start, end, e in table[h].tolist():
                rows = slice(start, min(start + bm, end))
                assert (expert_of[h, rows] == e).all()
                seen[h, rows] += 1
    assert (seen == 1).all()


def test_int8r_accuracy_beats_nvfp4_against_fp64(synth_head):
    plan = v2.Plan(synth_head.ids, synth_head.probs, 2)
    for kind, x in synth_head.x.items():
        truth = _exact_head_fp64(synth_head, x)
        err = {}
        for fmt in ("int8", "int8r", "nvfp4"):
            out = v3.run_experts(
                fmt, x, plan, iter([(*synth_head.up, *synth_head.down)]), [0], (synth_head.lut, synth_head.lut), (64, 64), 2048, 256
            )
            assert out.isfinite().all()
            err[fmt] = rel_err(out[:, 0], truth)
        assert err["int8"] < 0.03 and err["int8r"] < 0.03
        assert err["int8r"] * 3.0 < err["nvfp4"] < 0.25, (kind, err)
    assert not v1._FAILED


@pytest.mark.parametrize("fmt", ["int8", "int8r", "nvfp4"])
def test_tiling_and_window_invariance(clean_env, synth_head, fmt):
    plan = v2.Plan(synth_head.ids, synth_head.probs, 2)
    x = synth_head.x["gaussian"]
    base = v3.run_experts(
        fmt, x, plan, iter([(*synth_head.up, *synth_head.down)]), [0], (synth_head.lut, synth_head.lut), (64, 64), 2048, 256
    )
    clean_env.setenv("RLD_MAGI2_W3_UP_BM", "64")
    clean_env.setenv("RLD_MAGI2_W3_DOWN_BM", "32")
    clean_env.setattr(v2, "HIDDEN_ROWS", 29)
    alt = v3.run_experts(
        fmt, x, plan, iter([(*synth_head.up, *synth_head.down)]), [0], (synth_head.lut, synth_head.lut), (64, 64), 2048, 1
    )
    assert torch.equal(alt, base) if fmt != "nvfp4" else rel_err(alt, base) < 1e-5


@pytest.mark.parametrize("fmt", ["int8", "int8r", "nvfp4", "w4"])
def test_zero_cpu_gpu_sync_and_bounded_memory_at_real_scale(clean_env, fmt):
    """Prove 0 host-device reads on 46,611 tokens x 16 heads x 256 experts."""
    if fmt == "w4":
        clean_env.setenv("W4_MOE", "1")
        fmt = "int8r"
    H, E, d, S = 16, 256, 512, 46_611
    meta = lambda *s, t=torch.bfloat16: torch.empty(*s, dtype=t, device="meta")
    clean_env.setattr(v1, "_launch", lambda *a, **k: True)
    v1._h16("meta")
    refuse = lambda *a, **k: pytest.fail("CPU attempted to read a device tensor value")
    for name in ("item", "tolist", "cpu", "numpy", "__bool__", "__int__", "__float__", "__index__"):
        clean_env.setattr(torch.Tensor, name, refuse)
    e4 = torch.float8_e4m3fn
    weights = (
        meta(E, 4096, 128, t=torch.uint8),
        meta(E, 4096, 8, t=e4),
        meta(E, 4096, t=torch.float32),
        meta(E, 512, 512, t=torch.uint8),
        meta(E, 512, 32, t=e4),
        meta(E, 512, t=torch.float32),
    )
    lut = meta(1024, 2, t=torch.float32)
    plan = v2.Plan(meta(H, S, 6, t=torch.int64), meta(H, S, 6, t=torch.float32), E)
    with torch.no_grad(), NoSync(), PeakBytes() as p:
        out = v3.run_experts(fmt, meta(S, H, d), plan, iter([weights] * H), list(range(H)), (lut, lut), (64, 64), 2048, 128)
    assert out.shape == (S, H, d)
    assert p.peak / GIB < 4.5
    with pytest.raises(AssertionError), NoSync():
        torch.bincount(torch.zeros(4, dtype=torch.long), minlength=8)


def test_oom_error_is_never_swallowed(clean_env):
    class FullKernel:
        def __getitem__(self, grid):
            def run(*a, **k):
                raise torch.cuda.OutOfMemoryError("simulated OOM")

            return run

    clean_env.setattr(v1, "K", types.SimpleNamespace(rms_norm_kernel=FullKernel()))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        v1._launch("rms_norm_kernel", (1,), torch.device("cpu"))


def test_measured_w4_experts_match_int8r(synth_head, clean_env):
    from rld_magi2_turbo.kernels import w4_moe

    h = synth_head
    plan = w4_moe.v2.Plan(h.ids, h.probs, 2)
    def run(x, enabled):
        clean_env.setenv("W4_MOE", str(enabled))
        return v3.run_experts("int8r", x, plan, iter([(*h.up, *h.down)]), [0],
                              (h.lut, h.lut), (64, 64), 2048, 128)
    for x in h.x.values():
        assert w4_moe.usable(x, 2048)
        baseline = run(x, 0)
        assert torch.equal(run(x, 1), baseline)
    assert not w4_moe.v1._FAILED
