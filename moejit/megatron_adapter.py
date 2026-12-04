"""Attach MoEJIT to forward token dispatch and combine in Megatron-Core 0.15.2."""

import contextlib
import contextvars
import functools
import importlib.metadata
import math
import threading
import time
from collections.abc import Mapping
from operator import index

import torch
import torch.distributed as dist

from .control import ControlClient
from .predict import Predictor, instrumented_sites


_payload = contextvars.ContextVar("moejit_payload", default=None)
_install_lock = threading.RLock()
_installations = {}
_shared_patches = None


def _replace(stack, obj, name, factory):
    """Restore inherited methods as well as instance-local attributes on exit."""
    original = getattr(obj, name)
    had_local = name in vars(obj)
    previous = vars(obj).get(name)
    wrapped = functools.wraps(original)(factory(original))
    setattr(obj, name, wrapped)
    if had_local:
        stack.callback(setattr, obj, name, previous)
    else:
        stack.callback(delattr, obj, name)
    return wrapped


class _Layer:
    def __init__(self, name, module, client, threshold, members):
        self.name = name
        self.members = members
        self.router = module.router
        self.dispatcher = module.token_dispatcher
        self.client = client
        self.predictor = Predictor(self.dispatcher.ep_size, threshold=threshold)
        self.collective_site = instrumented_sites().collective_site
        self.forward_id = self.visit = -1
        self.pre_origin = None
        self.anchors = {}
        self.pending = set()
        self.local_tokens = 0
        self.row_bytes = 0
        self.loss_samples = []
        self.previous_loss = 1.0
        self.active = False
        self.primed = False

    def event(self, phase):
        return f"{self.members}/{self.forward_id}/{self.visit}/{self.name}/{phase}"

    def reset(self):
        for event in self.pending:
            self.client.discard(event)
        self.pending.clear()
        self.anchors.clear()
        self.loss_samples.clear()
        self.active = self.primed = False
        self.visit = -1

    def predict(self, phase, stage, split=None):
        key = (phase, self.row_bytes, self.local_tokens, self.pre_origin if stage == "pre-gate" else "router")
        anchor = time.monotonic_ns()
        # Keep the timing history warm across a stage change. Only the selected
        # stage computes byte rows and issues a scheduling request.
        self.anchors[phase, stage] = (key, anchor)
        if self.predictor.late != (stage == "pre-gate"):
            return
        rows = self.local_tokens * self.router.config.moe_router_topk if split is None else sum(split)
        forecast = self.predictor.forecast(
            key, anchor_ns=anchor, rows=rows, row_bytes=self.row_bytes, split_rows=split
        )
        if forecast.predicted_start_ns is not None:
            event = self.event(phase)
            self.pending.add(event)
            if stage == "pre-gate":
                self.client.forecast(event, forecast.predicted_start_ns, None, self.previous_loss,
                                     stage, total_bytes=forecast.total_bytes, row_bytes=self.row_bytes, phase=phase)
            else:
                self.client.forecast(event, forecast.predicted_start_ns, forecast.bytes_by_rank,
                                     self.previous_loss, stage)

    def begin(self, tokens, row_bytes, origin):
        self.visit += 1
        self.pre_origin = origin
        self.anchors.clear()
        self.local_tokens = tokens
        self.row_bytes = row_bytes
        self.predict("dispatch", "pre-gate")
        self.predict("combine", "pre-gate")

    def before_router(self, router, inputs):
        self.active = router.training and torch.is_grad_enabled()
        if not self.active:
            return
        x = inputs[0]
        tokens = x.numel() // x.shape[-1]
        row_bytes = x.shape[-1] * x.element_size()
        if self.primed:
            self.primed = False
            if (tokens, row_bytes) != (self.local_tokens, self.row_bytes):
                raise ValueError("prepared token count or row width differs from the router input")
        else:
            self.begin(tokens, row_bytes, "router")

    def after_router(self, router, inputs, output):
        if not self.active:
            return
        send = None
        if not self.predictor.late:
            routing_map = output[1]
            if routing_map.dtype != torch.bool or routing_map.ndim != 2:
                raise ValueError("expected a boolean [tokens, experts] routing map")
            # Each EP rank owns one contiguous block of experts in this dispatcher.
            by_rank = routing_map.reshape(self.local_tokens, self.dispatcher.ep_size,
                                          self.dispatcher.num_local_experts)
            send = by_rank.sum(dim=(0, 2), dtype=torch.int64).tolist()
        self.predict("dispatch", "post-gate", send)

    def capture_loss(self, original):
        def wrapped(activation, aux_loss_coeff, aux_loss, aux_loss_name, reduce_group):
            if self.active and aux_loss_name == "load_balancing_loss":
                self.loss_samples.append(aux_loss.detach())
            return original(activation, aux_loss_coeff, aux_loss, aux_loss_name, reduce_group)
        return wrapped

    def after_metadata(self, original):
        def wrapped(routing_map):
            counts = original(routing_map)
            if self.active:
                # Before Core starts its asynchronous host copy, output_splits is
                # a tensor on the producing stream. tolist() waits for these counts.
                # The dispatch receive row becomes the combine send row.
                send = None if self.predictor.late else self.dispatcher.output_splits.tolist()
                self.predict("combine", "post-gate", send)
            return counts
        return wrapped

    def payload_scope(self, phase):
        def decorate(original):
            def wrapped(*args, **kwargs):
                if not self.active:
                    return original(*args, **kwargs)
                token = _payload.set((self, phase))
                try:
                    return original(*args, **kwargs)
                finally:
                    _payload.reset(token)
                    if phase == "combine":
                        self.active = False
            return wrapped
        return decorate

    def launch(self, phase, original, group, input_, recv, send):
        ready = time.monotonic_ns()
        event = self.event(phase)
        output = self.collective_site(self.client.before_collective, event, original, group, input_, recv, send)
        self.pending.discard(event)
        # Train both timing histories against the unheld collective boundary.
        for stage in ("pre-gate", "post-gate"):
            key, anchor = self.anchors.pop((phase, stage))
            self.predictor.observe_start(key, anchor_ns=anchor, start_ns=ready, stage=stage)
        return output


def _wrap_all_to_all(original):
    def wrapped(group, input_, output_split_sizes_=None, input_split_sizes=None):
        scope = _payload.get()
        if scope is None or group is not scope[0].dispatcher.ep_group:
            return original(group, input_, output_split_sizes_, input_split_sizes)
        layer, phase = scope
        # The first all_to_all in token_dispatch carries the hidden-state rows.
        # The subsequent probability exchange uses the same native implementation.
        _payload.set(None)
        return layer.launch(phase, original, group, input_, output_split_sizes_, input_split_sizes)
    return wrapped


class MegatronAdapter(contextlib.ExitStack):
    """A scoped adapter for one training model and its expert-parallel group."""

    def stats(self):
        """Return a snapshot of this rank's control-plane counters."""
        return self.client.stats()

    def prepare_forward(self, local_tokens, row_bytes):
        """Forecast at forward entry using token counts and bytes per hidden row.

        A mapping keyed by stack name supplies different encoder and decoder
        token counts. Without this call, each router's pre-hook supplies its shape.
        """
        if self.closed or self.in_forward or self.prepared:
            raise RuntimeError("prepare_forward requires an installed adapter between microbatch forwards")
        if not self.model.training or not torch.is_grad_enabled():
            return
        row_bytes = index(row_bytes)
        if isinstance(local_tokens, Mapping):
            counts = []
            for layer in self.layers:
                stack = next((part for part in reversed(layer.name.split(".")) if part in ("encoder", "decoder")), None)
                key = layer.name if layer.name in local_tokens else stack
                counts.append(index(local_tokens[key]))
        else:
            counts = [index(local_tokens)] * len(self.layers)
        if row_bytes <= 0 or any(count < 0 for count in counts):
            raise ValueError("expected a positive row width and nonnegative token counts")
        try:
            for layer, count in zip(self.layers, counts):
                layer.forward_id = self.forward_id + 1
                layer.begin(count, row_bytes, "forward")
                layer.primed = True
            self.prepared = True
        except BaseException:
            self._clear_forward()
            raise

    def _enter_forward(self, model, inputs):
        if self.in_forward:
            raise RuntimeError("concurrent or recursive forwards of the same model are unsupported")
        self.in_forward = True
        self.forward_id += 1
        for layer in self.layers:
            layer.forward_id = self.forward_id

    def _clear_forward(self, *unused):
        for layer in self.layers:
            layer.reset()
        self.prepared = self.in_forward = False

    def _finish_forward(self, model, inputs, output):
        if not model.training or not torch.is_grad_enabled():
            return
        # Every EP rank participates, even if a router produced no loss sample.
        first = self.layers[0]
        if all(layer.loss_samples for layer in self.layers):
            mean = torch.stack([v for layer in self.layers for v in layer.loss_samples]).float().mean()
        else:
            mean = first.router.weight.new_tensor(float("nan"), dtype=torch.float32)
        dist.all_reduce(mean, group=self.loss_group)
        loss = (mean / self.loss_group_size).item()
        for layer in self.layers:
            layer.predictor.update_loss(loss)
            layer.previous_loss = loss if math.isfinite(loss) and loss >= 0 else 1.0


@contextlib.contextmanager
def _shared_dispatcher(token_dispatcher, moe_utils, identity, modules):
    """Share one module-level dispatcher hook while scoping interception to its owners."""
    global _shared_patches
    with _install_lock:
        if identity in _installations or any(modules & used for used in _installations.values()):
            raise RuntimeError("this job/EP group or its Megatron modules already have an adapter")
        if not _installations:
            with contextlib.ExitStack() as patches:
                # Core 0.15.2's optional TE import can leave this symbol undefined.
                if not moe_utils.HAVE_TE and not hasattr(moe_utils, "te_general_gemm"):
                    moe_utils.te_general_gemm = None
                    patches.callback(delattr, moe_utils, "te_general_gemm")
                _replace(patches, token_dispatcher, "all_to_all", _wrap_all_to_all)
                _shared_patches = patches.pop_all()
        _installations[identity] = modules
    try:
        yield
    finally:
        with _install_lock:
            del _installations[identity]
            if not _installations:
                _shared_patches.close()
                _shared_patches = None


def install(model, *, job, rank_leaves, endpoint, threshold=0.01, max_wait_ms=2.0, loss_group=None):
    """Install on every EP rank and return a context manager for the training loop.

    job identifies the training job across processes. rank_leaves gives the
    logical leaf index of each rank in EP group order. endpoint is the center
    controller's host:port. The adapter uses one training thread per rank.
    loss_group optionally synchronizes stage selection across this job's EP
    replicas. All members must enter the same training forwards in the same order.
    """
    if importlib.metadata.version("megatron-core") != "0.15.2":
        raise RuntimeError("the MoEJIT adapter requires megatron-core==0.15.2")
    from megatron.core.transformer.moe import moe_utils, token_dispatcher
    from megatron.core.transformer.moe.moe_layer import MoELayer

    layers = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, MoELayer)]
    if not layers:
        raise ValueError("model contains no Megatron MoELayer")
    group = layers[0][1].token_dispatcher.ep_group
    for _, layer in layers:
        dispatcher, config = layer.token_dispatcher, layer.config
        if (type(dispatcher) is not token_dispatcher.MoEAlltoAllTokenDispatcher
                or dispatcher.ep_group is not group or dispatcher.ep_size < 2 or dispatcher.tp_size != 1
                or config.pipeline_model_parallel_size != 1 or config.tensor_model_parallel_size != 1
                or config.context_parallel_size != 1 or layer.moe_layer_recompute or config.recompute_granularity
                or dispatcher.drop_and_pad or config.moe_expert_capacity_factor is not None
                or config.moe_router_padding_for_fp8 or getattr(config, "cuda_graph_impl", "none") != "none"
                or config.moe_router_load_balancing_type not in ("aux_loss", ["aux_loss"])
                or layer.router.get_aux_loss_coeff("aux_loss") <= 0):
            raise ValueError("expected eager, dropless aux_loss routing with the native alltoall "
                             "dispatcher, one EP group, TP/PP/CP=1 and no recomputation")

    handle = MegatronAdapter()
    try:
        handle.model = model
        handle.forward_id = -1
        handle.in_forward = handle.prepared = handle.closed = False
        ep_members = dist.get_process_group_ranks(group)
        handle.loss_group = group if loss_group is None else loss_group
        if loss_group is not None and not set(ep_members).issubset(dist.get_process_group_ranks(loss_group)):
            raise ValueError("loss_group must contain all members of the local EP group")
        handle.loss_group_size = dist.get_world_size(handle.loss_group)
        members = ",".join(map(str, ep_members))
        owned_modules = {obj for _, module in layers for obj in (module.router, module.token_dispatcher)}
        handle.enter_context(_shared_dispatcher(token_dispatcher, moe_utils, (str(job), members), owned_modules))
        client = ControlClient(endpoint, job, dist.get_rank(group), dist.get_world_size(group),
                               rank_leaves=rank_leaves, max_wait_ms=max_wait_ms)
        handle.client = client
        handle.callback(client.close)
        handle.layers = []
        handle.callback(setattr, handle, "closed", True)
        handle.callback(handle._clear_forward)
        for name, module in layers:
            layer = _Layer(name, module, client, threshold, members)
            handle.layers.append(layer)
            handle.callback(module.router.register_forward_pre_hook(layer.before_router).remove)
            handle.callback(module.router.register_forward_hook(layer.after_router).remove)
            _replace(handle, module.router, "attach_and_log_load_balancing_loss", layer.capture_loss)
            _replace(handle, module.token_dispatcher, "preprocess", layer.after_metadata)
            _replace(handle, module.token_dispatcher, "token_dispatch", layer.payload_scope("dispatch"))
            _replace(handle, module.token_dispatcher, "token_combine", layer.payload_scope("combine"))
        handle.callback(model.register_forward_pre_hook(handle._enter_forward).remove)
        handle.callback(model.register_forward_hook(handle._finish_forward).remove)
        handle.callback(model.register_forward_hook(handle._clear_forward, always_call=True).remove)
        return handle
    except BaseException:
        handle.close()
        raise
