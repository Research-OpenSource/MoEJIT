"""Rank-local forecasts of EP send volumes and unheld collective start times."""

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from operator import index
from statistics import median


@dataclass(frozen=True)
class Forecast:
    stage: str
    total_bytes: int
    bytes_by_rank: tuple[int, ...] | None
    predicted_start_ns: int | None


def _send_bytes(rows, row_bytes, peers, splits):
    rows, row_bytes, peers = index(rows), index(row_bytes), index(peers)
    if rows < 0 or row_bytes <= 0 or peers <= 0:
        raise ValueError("Invalid EP payload geometry")
    if splits is None:
        # The controller combines these source totals into the dispatch matrix
        # and transposes it for combine, including unequal source token counts.
        return rows * row_bytes
    counts = tuple(map(index, splits))
    if len(counts) != peers or any(n < 0 for n in counts) or sum(counts) != rows:
        raise ValueError("EP send counts must partition the payload across ranks")
    return tuple(n * row_bytes for n in counts)


def _volume_rule(environment, expression, operator, function, arguments, keywords):
    environment.modify(_send_bytes(*arguments, **keywords))


def _release_rule(environment, expression, operator, function, arguments, keywords):
    before_collective, event = arguments
    environment.modify(before_collective(event))


@lru_cache(maxsize=1)
def instrumented_sites():
    try:
        from predictor import analyzer, base, cfg, codes, expressions
    except ImportError as exc:
        raise ImportError("Make the pinned NetJIT checkout in README.md importable") from exc
    from . import _netjit_sites as sites

    # Check the original source CFG before NetJIT patches its AST in place.
    statements = codes.retrieve_ast(sites.collective_site).body
    release, launch = statements
    if codes.retrieve_cfg(sites.collective_site).is_sequential(release, launch) != cfg.Sequential.ALWAYS:
        raise RuntimeError("the release hook must lead directly to the native collective")
    analyzer.define_light_rule(
        expressions.FunctionCall, codes.retrieve_code_object(sites.forecast_marker), _volume_rule
    )
    analyzer.define_light_rule(
        expressions.FunctionCall, codes.retrieve_code_object(sites.release_marker), _release_rule
    )
    for site in (sites.forecast_site, sites.collective_site):
        analyzer.transform_function(site)
        if site.__code__ not in base.runtime_map:
            raise RuntimeError(f"NetJIT's analysis scope excludes {site.__name__}")
    if sites.forecast_site(1, 2, 1, None) != 2 or sites.forecast_site(3, 2, 2, (1,2)) != (2,4):
        raise RuntimeError("NetJIT could not initialize the EP volume rule")
    check = []
    marker = object()
    def native(*arguments):
        check.append(arguments)
        return marker
    result = sites.collective_site(check.append, "release", native, 1, 2, 3, 4)
    if result is not marker or check != ["release", (1, 2, 3, 4)]:
        raise RuntimeError("NetJIT could not initialize the EP release/collective hook")
    return sites


class Predictor:
    """Maintain separate time-to-launch histories for each layer path and gate stage."""

    def __init__(self, world_size, *, threshold=0.01, history_size=8):
        self.world_size = index(world_size)
        history_size = index(history_size)
        if self.world_size <= 0 or history_size <= 0 or not isfinite(threshold) or threshold <= 0:
            raise ValueError("Expected a positive EP size, history size and loss threshold")
        self.threshold = threshold
        self.late = False
        self._timing = defaultdict(lambda: deque(maxlen=history_size))
        self._volume = instrumented_sites().forecast_site

    def update_loss(self, weighted_loss):
        self.late = (weighted_loss is not None and isfinite(weighted_loss)
                     and 0 <= weighted_loss <= self.threshold)
        return self.late

    def forecast(self, key, *, anchor_ns, rows, row_bytes, split_rows=None):
        stage = "pre-gate" if split_rows is None else "post-gate"
        history = self._timing.get((key, stage))
        start_ns = index(anchor_ns) + int(median(history)) if history else None
        volume = self._volume(rows, row_bytes, self.world_size, split_rows)
        if split_rows is None:
            return Forecast(stage, volume, None, start_ns)
        return Forecast(stage, sum(volume), volume, start_ns)

    def observe_start(self, key, *, anchor_ns, start_ns, stage):
        """Train on the local call's readiness timestamp before any scheduled hold."""
        if stage not in ("pre-gate", "post-gate"):
            raise ValueError("Unknown gate stage")
        elapsed = index(start_ns) - index(anchor_ns)
        if elapsed < 0:
            raise ValueError("EP timestamps must use the same rank's monotonic clock")
        self._timing[(key, stage)].append(elapsed)
