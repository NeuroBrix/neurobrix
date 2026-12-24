"""The denoising loop of either branch over a toy denoiser, without a card: the real handler, the real stepper of the
declared scheduler, a container written on disk. The Triton handler's tensors are `HostTensor`s."""
import json
from types import SimpleNamespace

import numpy as np

from tests.unit.host_tensor import HostTensor, cat, put_under_the_triton_stepper
from tests.unit.scheduler.scheduler_configs import config

BRANCHES = ["pytorch", "triton"]
NEGATED = {"timestep_dtype": "float32", "timestep_scale": 1.0, "timestep_convention": "one_minus_t_over_1000",
           "output_sign": -1, "cfg_formula": "pos_plus_scale_diff",
           "guidance_schedule": "constant"}
PLAIN = {"timestep_dtype": "float32", "timestep_scale": 0.001, "timestep_convention": "identity", "output_sign": 1,
         "cfg_formula": "uncond_plus_scale_diff", "guidance_schedule": "constant"}
FLOW = config("FlowMatchEulerDiscreteScheduler")


def model_t(raw, conv):
    return (1000.0 - raw) / 1000.0 if conv["output_sign"] == -1 else raw / 1000.0


def guided(neg, pos, scale, conv):
    return -(pos + scale * (pos - neg)) if conv["output_sign"] == -1 else neg + scale * (pos - neg)


def flow_sigmas(steps, shift=3.0):
    base = np.linspace(1.0, 0.0, steps + 1)[:-1]
    return np.append(shift * base / (1.0 + (shift - 1.0) * base), 0.0)


def numbers(tensor):
    return np.asarray(tensor.array if isinstance(tensor, HostTensor) else tensor.detach().double().numpy(),
                      dtype=np.float64)


def dtype_of(tensor):
    return str(tensor.dtype).replace("torch.", "")


def put_under_the_triton_flows(monkeypatch):
    """The Triton denoising loop, image leg, speech head and list-batched twin on `HostTensor`."""
    import nbxtensor
    import neurobrix.triton.flow.image_gen as image_gen
    import neurobrix.triton.flow.iterative_process as loop
    import neurobrix.triton.flow.latent_conditioning as conditioning
    import neurobrix.triton.flow.next_token_diffusion as speech
    put_under_the_triton_stepper(monkeypatch)
    monkeypatch.setattr(nbxtensor, "Tensor", HostTensor)          # what the list-batched twin asks for at its calls
    for module in (loop, loop._torch_interop, image_gen, speech, conditioning):
        monkeypatch.setattr(module, "Tensor", HostTensor)
    monkeypatch.setattr(loop, "nbxtensor", SimpleNamespace(
        isfinite=lambda t: np.isfinite(t.array), all=lambda found: found.all()))
    for module in (image_gen, speech):
        monkeypatch.setattr(module, "nbxtensor", SimpleNamespace(cat=cat))


def tensor(branch, array, dtype="float32"):
    if branch == "triton":
        return HostTensor(array, dtype)
    import torch
    return torch.from_numpy(np.array(array)).to(getattr(torch, dtype))


def stepper(branch, facts):
    if branch == "triton":
        from neurobrix.triton.scheduler.factory import TritonSchedulerFactory as Factory
    else:
        from neurobrix.pytorch.core.module.scheduler.factory import SchedulerFactory as Factory
    return Factory.create(facts, "scheduler_config.json")


class Resolver:

    def __init__(self, branch, resolved):
        self.mode, self.loop_state = {"pytorch": "compiled", "triton": "triton"}[branch], {}
        self.resolved = dict(resolved)

    def get(self, key, default=None):
        return self.resolved.get(key, default)

    def set(self, key, value):
        self.resolved[key] = value


class Loop:
    """One loop over `experts` ({name: topology role}), each declaring `profile`; `predict(name, latents, t)` is the
    denoiser."""

    def __init__(self, branch, root, predict, *, start, profile, scheduler=FLOW, experts=None, defaults=None, steps=4,
                 dag=None, resolved=None, topology=None):
        from neurobrix.core.flow.base import FlowContext
        experts = experts or {"transformer": "denoiser"}
        for name in experts:
            member = root / "components" / name / "profile.json"
            member.parent.mkdir(parents=True, exist_ok=True)
            member.write_text(json.dumps({"config": {"latent_packing": None, **profile}}))
        topology = {
            "components": {name: {"type": "neural", "role": role, "interface": {
                "inputs": ["x", "t"], "outputs": ["output_0"]}} for name, role in experts.items()},
            "connections": [], "extracted_values": {}, "flow": {"type": "iterative_process", "pre_loop": [],
                "post_loop": [], "loop": {"driver": "scheduler", "components": list(experts), "state_input": "x",
                                          "state_variable": "global.x", "index_variable": "global.t"}},
            **(topology or {})}
        self.driver, self.predict, self.calls, self.unloaded = stepper(branch, scheduler), predict, [], []
        self.resolver = Resolver(branch, {"global.x": start, "global.num_inference_steps": steps, **(resolved or {})})
        ctx = FlowContext(
            pkg=SimpleNamespace(topology=topology, manifest={"family": "image", "model_name": "M"}, cache_path=root,
                                defaults={"boundary_ratio": None, **(defaults or {})}, variables={}),
            plan=SimpleNamespace(components={}), strategy=None, modules={"scheduler": self.driver},
            executors={name: SimpleNamespace(_dag=dag or {}) for name in experts}, variable_resolver=self.resolver,
            connections_index={}, loop_id="primary_loop", primary_device="cpu", nbx_path_str="")
        if branch == "triton":
            from neurobrix.triton.flow.iterative_process import TritonIterativeProcessHandler as Handler
        else:
            from neurobrix.pytorch.core.flow.iterative_process import IterativeProcessHandler as Handler
        self.handler = Handler(ctx, self._execute, lambda comp, out: out["output_0"] if isinstance(out, dict) else out,
                               unload_weights_fn=lambda comp, *a, **k: self.unloaded.append(comp))
        self.checkpoint = None
        self.handler._open_checkpoint = lambda steps: self.checkpoint

    def _execute(self, name, phase, timestep=None):
        t = timestep if timestep is not None else self.resolver.loop_state["primary_loop"]
        latents = self.resolver.resolved.get(f"{name}.x.0", self.resolver.resolved["global.x"])
        self.calls.append((name, float(numbers(t).reshape(-1)[0]), dtype_of(latents)))
        return self.predict(name, latents, t)

    def run(self):
        names = self.handler.ctx.pkg.topology["flow"]["loop"]["components"]
        self.handler._execute_main_loop("scheduler", names, do_cfg=False, guidance_scale=0.0)
        return self.resolver.get("global.x")
