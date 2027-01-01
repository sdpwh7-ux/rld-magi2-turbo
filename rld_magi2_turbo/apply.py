"""Six-step presets and reversible hooks for MAGI-2-ComfyUI."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from functools import wraps
from inspect import Parameter, signature
from pathlib import Path

from . import __version__
from .clock import Clock
from .schedule import SCHEDULE_PROFILES, Schedule, validate_request

PINNED_COMMIT = "4fe39197dec399989f9baae381868495d6822dd1"
PRESET_DIR = Path(__file__).resolve().parent / "presets"
MARK = "from rld_magi2_turbo.kernels import ops as _rld_ops"
OPS, PIPE, NODES, ATTN = "backend/w4a8_ops.py", "backend/pipeline.py", "nodes.py", "backend/attention.py"

ENV_KEYS = (
    "W4_MOE", "W4_TIDY", "W4_ATTN", "RLD_MAGI2_SCHED_RESOLUTION",
    "RLD_MAGI2_FUSED",
    "RLD_MAGI2_NONMOE_VRAM",
    "RLD_MAGI2_PERSIST_CACHE",
    "RLD_MAGI2_V2",
    "RLD_MAGI2_MOE_FUSED",
    "RLD_MAGI2_MOE_GEMM_DTYPE",
    "RLD_MAGI2_MOE_BM",
    "RLD_MAGI2_ROUTE_FUSED",
    "RLD_MAGI2_LINEAR_SPLIT",
    "RLD_MAGI2_LORA_INPLACE",
    "RLD_MAGI2_FP8",
    "RLD_MAGI2_W3",
    "RLD_MAGI2_W3_MOE",
    "RLD_MAGI2_W3_DENSE",
    "RLD_MAGI2_W3_UP_BM",
    "RLD_MAGI2_W3_DOWN_BM",
    "RLD_MAGI2_W3_TOPK",
    "RLD_MAGI2_W3_SOL",
    "RLD_MAGI2_W3_SOL_LOCK",
    "RLD_MAGI2_SCHED_ON",
    "RLD_MAGI2_SCHED_STEPS",
    "RLD_MAGI2_SCHED_PROFILE",
    "RLD_MAGI2_SCHED_GRID",
    "RLD_MAGI2_SCHED_K",
    "RLD_MAGI2_SCHED_R",
    "RLD_MAGI2_SCHED_PROTECT",
    "RLD_MAGI2_SCHED_TAU",
)


@dataclass(frozen=True)
class TurboConfig:
    """Resolved runtime configuration for a single-GPU MAGI-2 preset."""

    name: str
    version: str
    route: None
    prediction: str
    width: int
    height: int
    seconds: float
    native_fps: float
    output_fps: float
    vram_cache_gb: float
    ram_cache_gb: float
    tile_size: int
    experts_per_batch: int
    token_chunk: int
    schedule: Schedule
    clock: Clock
    env: dict[str, str]
    rife: dict | None

    @property
    def schedule_profile(self) -> str:
        return self.schedule.profile_name

    def sample_kwargs(self) -> dict:
        return dict(width=self.width, height=self.height, seconds=self.seconds,
                    fps=self.native_fps, **self.schedule.kwargs())

    def render(self, frames, audio, dst, **options):
        """Use the selected clock and run interpolation only for turbo."""
        from .rife_gpu import RifeEngine, render_mp4

        engine = None
        if self.rife:
            engine = RifeEngine(batch=self.rife["batch_size"], scale=self.rife["scale"])
        return render_mp4(frames, audio, self.clock, dst, engine=engine, **options)


def load_preset(preset: str | Path = "turbo", *, resolution: str = "540p", attention: bool = False) -> TurboConfig:
    """Resolve a packaged preset or validate an explicit JSON path."""
    key = str(preset).removesuffix(".json")
    path = PRESET_DIR / f"{key}.json" if key in SCHEDULE_PROFILES else Path(preset)
    if not path.is_file():
        raise FileNotFoundError(f"unknown preset {preset!r}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    name = raw["name"]
    if raw.get("version") != __version__ or raw.get("route", False) is not None:
        raise ValueError("use the current release with route=None")
    if raw.get("prediction") != ("B" if name == "native24_fast" else "off"):
        raise ValueError("prediction is restricted to native24_fast")
    if type(attention) is not bool or (attention and name == "native24_pure"):
        raise ValueError("the dense reference requires attention=False")
    schedule = Schedule.from_profile(name)
    validate_request(raw)
    spec = raw["schedule"]
    validate_request(spec)
    actual = Schedule(spec["grid"], tuple(spec["experts"]), tuple(spec["ratios"]),
                      spec["protect"], spec["tau"], name)
    if actual != schedule or (key in SCHEDULE_PROFILES and key != name):
        raise ValueError("preset name and schedule disagree")
    env = raw["env"]
    required = {**schedule.env_overrides(), "W4_MOE": "1", "W4_TIDY": "1", "W4_ATTN": "0",
                "RLD_MAGI2_FUSED": "1", "RLD_MAGI2_MOE_FUSED": "1", "RLD_MAGI2_V2": "1", "RLD_MAGI2_W3_MOE": "int8r",
                "RLD_MAGI2_W3_DENSE": "base", "RLD_MAGI2_W3_UP_BM": "32",
                "RLD_MAGI2_W3_DOWN_BM": "64", "RLD_MAGI2_FP8": "0",
                "RLD_MAGI2_W3": "1", "RLD_MAGI2_ROUTE_FUSED": "1"}
    if set(env) != set(ENV_KEYS) or any(env.get(k) != v for k, v in required.items()):
        raise ValueError("inconsistent kernel or six-step environment")
    turbo = name == "turbo"
    if (raw["native_fps"], raw["output_fps"]) != ((12.5, 25) if turbo else (24, 24)):
        raise ValueError("preset clock mismatch")
    rife = raw["rife"]
    if turbo and (not rife or rife.get("model") != "RIFE 4.25 Lite"
                  or rife.get("batch_size") != 8 or rife.get("scale") != 1.0):
        raise ValueError("preset interpolation mismatch")
    if not turbo and rife is not None:
        raise ValueError("preset interpolation mismatch")
    schedule = Schedule.from_profile(name, resolution)
    if resolution == "720p":
        raw.update(width=1280, height=720, tile_size=512)
        env.update(schedule.env_overrides())
    if (raw["width"], raw["height"]) != ((896, 512) if resolution == "540p" else (1280, 720)):
        raise ValueError("preset dimensions do not match resolution")
    env["W4_ATTN"] = "1" if attention else "0"
    clock = Clock.plan(raw["native_fps"], raw["seconds"])
    clock.info(raw["width"], raw["height"])
    raw.pop("steps", None)
    return TurboConfig(**{**raw, "clock": clock, "schedule": schedule})


def guard_sampler(fn):
    """Apply the active schedule even when the host calls sample_latents directly."""
    sig = signature(fn)
    extra = next((p.name for p in sig.parameters.values() if p.kind == Parameter.VAR_KEYWORD), None)

    @wraps(fn)
    def guarded(*args, **kwargs):
        active = Schedule.from_env()
        call = sig.bind_partial(*args, **kwargs)
        options = call.arguments.setdefault(extra, {}) if extra else {}
        supplied = {**options, **call.arguments}
        validate_request(supplied, active=active is not None)
        if active is None:
            return fn(*args, **kwargs)
        if supplied.get("sampler") is not None or supplied.get("batch_size", 1) != 1:
            raise ValueError("use Euler and batch_size=1")
        settings = active.kwargs()
        settings["fps"] = 12.5 if active.profile_name == "turbo" else 24.0
        for key, value in settings.items():
            if key in sig.parameters:
                call.arguments[key] = value
            elif extra:
                options[key] = value
            else:
                raise TypeError(f"upstream sampler lacks {key}")
        with ExitStack() as stack:
            if os.getenv("W4_ATTN") == "1":
                if active.profile_name == "native24_pure":
                    raise ValueError("the dense reference requires attention off")
                from .kernels.w4_attention import attention_checks
                stack.enter_context(attention_checks())
            if active.profile_name == "native24_fast":
                from .taylor import prediction
                expected = (1280, 720) if active.resolution == "720p" else (896, 512)
                if (supplied.get("width"), supplied.get("height")) != expected:
                    raise ValueError("select the matching resolution for native24_fast")
                if any(supplied.get(k) is not None for k in ("first_frame", "guide_audio", "ref_latents")):
                    raise ValueError("native24_fast is calibrated only for text-to-video")
                stack.enter_context(prediction())
            return fn(*call.args, **call.kwargs)
    guarded._rld_guard = True
    return guarded


def enable(
    preset: str | Path = "turbo",
    *,
    resolution: str = "540p",
    attention: bool = False,
    transformer_module=None,
    lora_module=None,
    sequence_cls=None,
    pipeline_module=None,
) -> TurboConfig:
    """Enable RLD MAGI-2 Turbo in one call, applying preset environment switches and optional hooks."""
    cfg = load_preset(preset, resolution=resolution, attention=attention)
    os.environ.update(cfg.env)
    if transformer_module is not None:
        from .kernels import ops

        ops.install_fused(transformer_module, lora_module=lora_module)
    if sequence_cls is not None:
        from .kernels import step_dispatch

        step_dispatch.install_sequence_hooks(sequence_cls)
    if pipeline_module is not None:
        from . import tail

        tail.install(pipeline_module)
    return cfg


def disable() -> None:
    """Disable all RLD MAGI-2 Turbo switches for bit-exact upstream fallback."""
    for key in ENV_KEYS:
        os.environ.pop(key, None)
    os.environ["RLD_MAGI2_FUSED"] = "0"
    os.environ["RLD_MAGI2_V2"] = "0"
    os.environ["RLD_MAGI2_W3"] = "0"
    os.environ["RLD_MAGI2_SCHED_ON"] = "0"


# ---------------------------------------------------------------------------
# Reversible ComfyUI repository patcher
# ---------------------------------------------------------------------------

EDITS: list[tuple[str, str, str]] = [
    (
        OPS,
        "from .card_memory import tidy\n",
        "from .card_memory import tidy\n"
        "from rld_magi2_turbo.kernels import ops as _rld_ops, moe_runtime as _rld_v2, step_dispatch as _rld_w3\n"
        "from rld_magi2_turbo.taylor import register_wrapper as _rld_register\n"
        "tidy = _rld_ops.lazy_tidy(tidy)\n",
    ),
    (
        OPS,
        '        """After an out of memory error: no expert weights stay on the card any more."""\n',
        '        """After an out of memory error: no expert weights stay on the card any more."""\n'
        "        _rld_ops.free_card(self)\n",
    ),
    (OPS, "    def close(self) -> None:\n", "    def close(self) -> None:\n        _rld_ops.close(self)\n"),
    (
        PIPE,
        "        magi2_mod._magi2_w4a8_mhc_patched = True\n",
        "        magi2_mod._magi2_w4a8_mhc_patched = True\n\n"
        "    from rld_magi2_turbo.kernels import ops as _rld_ops, step_dispatch as _rld_w3\n"
        "    from . import lora as _lora_mod\n"
        "    from .native.sequence import Sequence as _Seq\n"
        "    _rld_ops.install_fused(magi2_mod, lora_module=_lora_mod)\n"
        "    _rld_w3.install_sequence_hooks(_Seq)\n",
    ),
    (
        OPS,
        "                    return tokens, weights, head_x, head_x_rot, counts\n",
        "                    return tokens, weights, head_x, head_x_rot, counts, order\n",
    ),
    (
        OPS,
        "                        if head_out is not None:\n                            out[:, head_now] = head_out\n",
        "                        if head_out is not None:\n                            head_out.finish(out, head_now, weights)\n",
    ),
    (
        OPS,
        "                        tokens, weights, head_x, head_x_rot, all_counts = _head_routing(h)\n"
        "                        head_now, head_out = h, torch.zeros(S, d, dtype=torch.float32, device=x.device)\n",
        "                        tokens, weights, head_x, head_x_rot, all_counts, order = _head_routing(h)\n"
        "                        head_now, head_out = h, _rld_ops.HeadSum(S, d, moe.top_k, order, x.dtype)\n",
    ),
    (
        OPS,
        "                            sub_outputs = torch.empty(sub_tokens_n, d, dtype=x.dtype, device=dev)\n",
        "                            sub_outputs = head_out.slot(tok_offset, sub_tokens_n)\n",
    ),
    (
        OPS,
        "                                    hidden = _swiglu7_fast(gu_out)\n"
        "                                    del gu_out\n"
        "                                    hidden_rot = rotate_groups(hidden, dn_rot).contiguous()\n"
        "                                    del hidden\n"
        "                                    sub_outputs[rel_tok",
        "                                    hidden_rot = _rld_ops.swiglu_rotate(gu_out, dn_rot, _swiglu7_fast, rotate_groups)\n"
        "                                    del gu_out\n"
        "                                    sub_outputs[rel_tok",
    ),
    (
        OPS,
        "                    for lo in range(0, sub_tokens_n, 1 << 19):  # FP32 copies of a long video would take GBs\n"
        "                        part = slice(lo, lo + (1 << 19))\n"
        "                        head_out.index_add_(0, sub_toks[part], sub_outputs[part].float() * sub_wts[part, None])\n",
        "                    head_out.add(tok_offset, sub_outputs, sub_toks, sub_wts)\n",
    ),
    (
        OPS,
        "                if head_out is not None:\n                    out[:, head_now] = head_out\n                return out\n",
        "                if head_out is not None:\n                    head_out.finish(out, head_now, weights)\n                return out\n",
    ),
    (
        OPS,
        "        self.batch_size = max(1, int(batch_size))\n",
        "        self.batch_size = max(1, int(batch_size))\n"
        "        _rld_register(self)\n"
        '        self._rld_plain = not (progressive_experts_dir and progressive_bpw and progressive_bpw != "Off")\n'
        "        self.vram_cache_bytes = _rld_ops.expert_budget(self, self.vram_cache_bytes, safetensors_path)\n",
    ),
    (
        OPS,
        "        self.vram_cache_bytes = int(max(0.0, gb) * 1024**3)\n",
        "        self.vram_cache_bytes = _rld_ops.expert_budget(self, int(max(0.0, gb) * 1024**3), self._rld_model)\n",
    ),
    (
        OPS,
        "    def _get_non_moe_dict(self, layer_idx: int) -> dict[str, Tensor]:\n",
        "    def _get_non_moe_dict(self, layer_idx: int) -> dict[str, Tensor]:\n"
        "        return _rld_ops.non_moe(self, layer_idx, self._get_non_moe_dict_host)\n\n"
        "    def _get_non_moe_dict_host(self, layer_idx: int) -> dict[str, Tensor]:\n",
    ),
    (
        OPS,
        "            or next_idx in self._layer_non_moe_cache\n",
        "            or next_idx in self._layer_non_moe_cache\n"
        "            or _rld_ops.no_prefetch(self, next_idx)\n",
    ),
    (
        OPS,
        "            moe._experts = _batched_experts\n",
        "            moe._experts = _rld_v2.experts(\n"
        "                self, layer_idx, moe, pack, (gu_prefix, dn_prefix), (gu_cb, dn_cb), (gu_gs, dn_gs), (gu_rot, dn_rot),\n"
        "                bool(want_triton and is_qtip and not is_qtip15), _batched_experts,\n"
        "            )\n",
    ),
    (
        OPS,
        "        layer = self.model.block.layers[layer_idx]\n        last_layer.set(",
        "        layer = self.model.block.layers[layer_idx]\n        _rld_w3.enter(self)\n        last_layer.set(",
    ),
    (
        OPS,
        "                moe.top_k = max(1, min(int(self.top_k_override), moe.num_experts))\n",
        "                moe.top_k = max(1, min(int(self.top_k_override), moe.num_experts))\n"
        "            _rld_w3.set_top_k(moe)\n",
    ),
    (
        ATTN,
        "import torch\n\nbackend = ContextVar(",
        "import torch\n\nfrom rld_magi2_turbo.kernels import step_dispatch as _rld_w3, w4_attention as _rld_attention\n\nbackend = ContextVar(",
    ),
    (
        ATTN,
        "                            tau=tau, key_bias=logits, sink_blocks=[valid // 64, valid // 64 + 1])\n",
        "                            key_bias=logits, **_rld_w3.sol_options(tau, valid))\n",
    ),
]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ComfyUIPatcher:
    """Atomic, syntax-checked, reversible patcher for Alissonerdx/MAGI-2-ComfyUI."""

    def __init__(self, repo: Path) -> None:
        self.repo = Path(repo)
        self.store = self.repo / ".rld_turbo_patches"
        self.manifest = self.store / "manifest.json"

    def state(self) -> dict | None:
        if not self.manifest.is_file():
            return None
        data = json.loads(self.manifest.read_text(encoding="utf-8"))
        if MARK not in (self.repo / OPS).read_text(encoding="utf-8"):
            return {**data, "stale": True}
        return data

    def revert(self, force: bool = False) -> bool:
        data = self.state()
        if data is None:
            return False
        changed = [f for f, h in data["patched"].items() if _sha256((self.repo / f).read_bytes()) != h]
        restore = [f for f in data["patched"] if not (data.get("stale") and f == OPS)]
        if data.get("stale"):
            changed = [f for f in changed if f != OPS]
        if changed and not force:
            raise SystemExit(
                f"Files modified after patching: {', '.join(changed)}. Re-run with --force to discard local edits."
            )
        for f in restore:
            shutil.copy2(self.store / f.replace("/", "__"), self.repo / f)
        shutil.rmtree(self.store)
        return True

    def render(self, preset: str = "turbo", *, resolution="540p", attention=False) -> dict[str, str]:
        targets = (OPS, PIPE, ATTN)
        text = {f: (self.repo / f).read_text(encoding="utf-8") for f in targets}
        for i, (f, old, new) in enumerate(EDITS):
            found = text[f].count(old)
            if found != 1:
                raise SystemExit(
                    f"Patch anchor {i} in {f} matched {found} times (expected 1). "
                    f"Verify repository commit matches {PINNED_COMMIT[:8]}."
                )
            text[f] = text[f].replace(old, new)
        # Redirect only the Sol call with our validated sink and ratio arguments.
        marker = text[ATTN].index("**_rld_w3.sol_options(")
        pos = text[ATTN].rfind("ck.sol_attn(", 0, marker)
        if pos < 0:
            raise SystemExit("could not locate the upstream Sol call")
        text[ATTN] = text[ATTN][:pos] + "_rld_attention.attend(ck, " + text[ATTN][pos+len("ck.sol_attn("):]
        name = Schedule.from_profile(preset, resolution).profile_name
        text[PIPE] += (
            "\nfrom rld_magi2_turbo.apply import enable as _rld_enable, guard_sampler as _rld_guard\n"
            f"_rld_config = _rld_enable({name!r}, resolution={resolution!r}, attention={attention!r})\n"
            "sample_latents = _rld_guard(sample_latents)\n"
        )
        for f, src in text.items():
            compile(ast.parse(src, filename=f), f, "exec")
        return text

    def apply(self, preset: str = "turbo", *, resolution="540p", attention=False) -> None:
        Schedule.from_profile(preset)
        load_preset(preset, resolution=resolution, attention=attention)
        self.revert()
        targets = (OPS, PIPE, ATTN)
        before = {f: (self.repo / f).read_bytes() for f in targets}
        text = self.render(preset, resolution=resolution, attention=attention)
        self.store.mkdir()
        for f, data in before.items():
            (self.store / f.replace("/", "__")).write_bytes(data)
        self.manifest.write_text(
            json.dumps(
                {
                    "version": __version__, "resolution": resolution, "attention": attention,
                    "preset": preset,
                    "original": {f: _sha256(d) for f, d in before.items()},
                    "patched": {f: _sha256(text[f].encode("utf-8")) for f in before},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        for f, src in text.items():
            tmp = self.repo / (f + ".tmp")
            tmp.write_bytes(src.encode("utf-8"))
            tmp.replace(self.repo / f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply or revert RLD MAGI-2 Turbo hooks on MAGI-2-ComfyUI")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--resolution", choices=("540p", "720p"), default="540p")
    parser.add_argument("--w4-attn", action="store_true", help="Opt into calibrated INT8 attention")
    parser.add_argument("--preset", choices=tuple(SCHEDULE_PROFILES), default="turbo")
    parser.add_argument("--repo", type=Path, required=True, help="Path to Alissonerdx/MAGI-2-ComfyUI clone")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--revert", action="store_true", help="Restore original repository files")
    action.add_argument("--status", action="store_true", help="Print patch status")
    parser.add_argument("--force", action="store_true", help="Discard local edits when reverting")
    args = parser.parse_args()
    if not (args.repo / OPS).is_file():
        raise SystemExit(f"{args.repo} is not a MAGI-2-ComfyUI directory")
    patcher = ComfyUIPatcher(args.repo)
    if args.status:
        st = patcher.state()
        if st is None:
            print("clean")
        elif st.get("stale"):
            print("patched (stale w4a8_ops.py)")
        else:
            print("patched", st.get("version"), st.get("preset"), st.get("resolution"), "attention", st.get("attention"))
    elif args.revert:
        print("Reverted" if patcher.revert(args.force) else "Nothing to revert")
    else:
        head = subprocess.run(
            ["git", "-C", str(args.repo), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        if head and head != PINNED_COMMIT:
            print(f"WARNING: HEAD is {head[:8]}; anchors verified against {PINNED_COMMIT[:8]}", file=sys.stderr)
        patcher.apply(args.preset, resolution=args.resolution, attention=args.w4_attn)
        print(f"Applied {args.preset} hooks (syntax verified). Restart ComfyUI before rendering.")


if __name__ == "__main__":
    main()
