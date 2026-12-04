"""Cooperative, deadline-bounded admission of EP collectives on a private fabric.

The control service receives forecast metadata only. Training ranks always execute
their original collective, in program order, even when every control packet is lost.
Ranks translate local monotonic timestamps with background clock probes. Peer
proxies exchange relative intervals and can operate with slightly stale quotas.
"""

import argparse
import bisect
import collections
import json
import math
import select
import signal
import socket
import threading
import time
import zlib
from dataclasses import dataclass, field
from operator import index


NS = 1_000_000_000
clock = time.monotonic_ns


def parse_endpoint(value):
    if isinstance(value, str):
        host, port = value.rsplit(":", 1)
    else:
        host, port = value
    return socket.gethostbyname(host), int(port)


def send(sock, addr, message):
    data = json.dumps(message, separators=(",", ":"), allow_nan=False).encode()
    if len(data) > 60000:
        return False
    try:
        return sock.sendto(data, addr) == len(data)
    except OSError:
        return False


def shares(capacity, demands, weights):
    """Weighted max-min water filling, capped at each job's demand (bytes/s)."""
    left, active, result = capacity, set(demands), {}
    while active:
        unit = left / sum(weights[j] for j in active)
        satisfied = [j for j in sorted(active) if demands[j] <= unit * weights[j]]
        if not satisfied:
            result.update((j, unit * weights[j]) for j in active)
            break
        for j in satisfied:
            result[j] = demands[j]
            left -= demands[j]
            active.remove(j)
    return result


class ControlClient:
    """One client per EP communicator/rank. Event IDs must agree across ranks."""

    def __init__(self, endpoint, job, rank, world_size, rank_leaves, max_wait_ms=2.0):
        self.address = parse_endpoint(endpoint)
        self.job = str(job)
        self.rank = rank
        self.n = world_size
        self.leaves = list(rank_leaves)
        if (not 1 <= world_size <= 256 or len(self.leaves) != world_size
                or not 0 <= rank < world_size or min(self.leaves) < 0
                or not 0 <= max_wait_ms <= 100):
            raise ValueError("invalid EP control configuration")
        self.max_wait = round(max_wait_ms * 1_000_000)
        self.nodes = ()
        self.clock_samples = collections.defaultdict(lambda: collections.deque(maxlen=8))
        self.records = {}
        self._counts = dict(pre_forecasts_sent=0, post_forecasts_sent=0,
                            releases_applied=0, collectives_held=0)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(("", 0))
            self.sock.setblocking(False)
            self.thread = threading.Thread(target=self._receive, daemon=True)
            self.thread.start()
        except BaseException:
            self.sock.close()
            raise

    def _receive(self):
        next_hello = 0
        while not self.stop.is_set():
            now = clock()
            if now >= next_hello:
                # Estimate this rank's offset to each planner using a four-timestamp
                # exchange; monotonic clocks have unrelated origins on different hosts.
                owner = self._owner()
                for target in {self.address, owner} - {None}:
                    send(self.sock, target, {"t": "hello", "sent": clock()})
                next_hello = now + (NS if self.nodes else NS // 20)
            if not select.select([self.sock], [], [], .025)[0]:
                continue
            try:
                data, addr = self.sock.recvfrom(60000)
                m = json.loads(data)
                now = clock()
                if m["t"] in ("directory", "clock") and (addr == self.address or addr == self._owner()):
                    if m["t"] == "directory" and addr == self.address:
                        nodes = tuple(parse_endpoint(x) for x in m["nodes"])
                        if nodes != self.nodes:
                            self.nodes = nodes
                            next_hello = 0
                    if "sent" in m:
                        span = now - m["sent"] - (m["reply"] - m["received"])
                        if 0 <= span <= NS:
                            offset = ((m["received"] - m["sent"]) + (m["reply"] - now)) // 2
                            with self.lock:
                                self.clock_samples[addr].append((span, offset))
                elif m["t"] == "release" and m["job"] == self.job:
                    with self.lock:
                        rec = self.records.get(m["event"])
                        if (rec and addr == rec["target"] and m["version"] == rec["version"]
                                and m["nonce"] == rec["tx"] and now <= rec["deadline"]):
                            # Convert delta relative to this rank's own send anchor.
                            rec["release"] = rec["tx"] + m["delta"] if m["wait"] else 0
                            rec["arrival"] = now
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                continue

    def _owner(self):
        if not self.nodes or max(self.leaves) >= len(self.nodes):
            return None
        leaves = sorted(set(self.leaves))
        return self.nodes[leaves[zlib.crc32(self.job.encode()) % len(leaves)]]

    def forecast(self, event, start_ns, send_bytes, loss, stage, version=1, *,
                 total_bytes=None, row_bytes=None, phase=None):
        """Send a dispatch total pre-gate, or actual per-destination bytes post-gate."""
        event = str(event)
        pre = stage in ("pre", "pre-gate")
        if not pre and stage not in ("post", "post-gate"):
            raise ValueError("stage must be pre or post")
        if not math.isfinite(loss):
            raise ValueError("loss must be finite")
        if pre:
            target = self.address
            if total_bytes is None:
                # Compatibility with callers that materialize a dispatch estimate locally.
                legacy_row = tuple(map(index, send_bytes))
                if len(legacy_row) != self.n or min(legacy_row) < 0:
                    raise ValueError("invalid pre-gate send row")
                total_bytes = sum(legacy_row)
            total_bytes = index(total_bytes)
            row_bytes = 1 if row_bytes is None else index(row_bytes)
            phase = "dispatch" if phase is None else phase
            if (phase not in ("dispatch", "combine") or row_bytes <= 0 or
                    total_bytes < 0 or total_bytes % row_bytes):
                raise ValueError("invalid pre-gate payload geometry")
            payload = dict(total=total_bytes, row_bytes=row_bytes, phase=phase)
        else:
            row = list(map(index, send_bytes))
            if len(row) != self.n or min(row) < 0:
                raise ValueError("invalid post-gate send row")
            payload = dict(row=row)
            target = self._owner()
            if target is None:
                return False
        now = clock()
        if start_ns <= now:
            return False
        with self.lock:
            old = self.records.get(event)
            if old and old["version"] >= version:
                return False
            self.records[event] = dict(tx=now, target=target, version=version,
                                       deadline=start_ns, release=None, arrival=None)
            samples = self.clock_samples.get(target)
            # A relative lead serves as a bootstrap until the first clock reply.
            if samples:
                payload["planner_tx"] = now + min(samples)[1]
        message = dict(
            t="forecast", job=self.job, event=event, rank=self.rank, leaves=self.leaves,
            version=version, nonce=now, lead=int(start_ns - now),
            loss=float(loss), pre=pre, **payload,
        )
        sent = send(self.sock, target, message)
        with self.lock:
            if sent:
                self._counts["pre_forecasts_sent" if pre else "post_forecasts_sent"] += 1
            elif self.records.get(event, {}).get("tx") == now:
                self.records.pop(event)
        return sent

    def before_collective(self, event):
        """Apply a matching release already received. Return the time held in ns."""
        now = clock()
        with self.lock:
            rec = self.records.pop(str(event), None)
        if rec is None or rec["arrival"] is None or rec["arrival"] > now:
            return 0
        release = rec["release"]
        if release == 0:
            with self.lock:
                self._counts["releases_applied"] += 1
            return 0
        if release is None or release <= now or release - now > self.max_wait:
            return 0
        wait_until(release)
        elapsed = clock() - now
        with self.lock:
            self._counts["releases_applied"] += 1
            self._counts["collectives_held"] += 1
        return elapsed

    def stats(self):
        """Rank-local counts of sent forecasts, honored decisions and actual holds."""
        with self.lock:
            return self._counts.copy()

    def discard(self, event):
        """Drop the local decision for a forecast whose collective will not run."""
        with self.lock:
            self.records.pop(str(event), None)

    def close(self):
        self.stop.set()
        self.thread.join()
        self.sock.close()


def wait_until(release):
    """Local relative-delay enforcement, using this process's monotonic clock."""
    remaining = release - clock()
    if remaining > 150_000:
        time.sleep((remaining - 100_000) / NS)
    while clock() < release:
        pass


@dataclass
class Event:
    version: int
    first: int
    leaves: tuple
    phase: str | None = None
    row_bytes: int = 1
    rows: dict = field(default_factory=dict)
    offers: dict = field(default_factory=dict)
    links: dict | None = None
    loss_sum: float = 0.0

    @property
    def ready(self):
        return len(self.rows) == len(self.leaves)

    @property
    def start(self):
        return max(row[2] + row[3] for row in self.rows.values())

    @property
    def deadline(self):
        return min(row[2] + row[3] for row in self.rows.values())

    def traffic(self):
        """Sum rank-to-rank bytes on source uplinks and destination downlinks."""
        if self.links is not None:
            return self.links
        links = collections.Counter()
        for rank, (_, _, _, _, sizes) in self.rows.items():
            src = self.leaves[rank]
            if self.phase is not None:
                # The per-rank pre-gate total describes forward dispatch in both
                # directions. Expand in whole tokens, then transpose for combine.
                each, extra = divmod(sizes // self.row_bytes, len(self.leaves))
                sizes = ((each + (i < extra)) * self.row_bytes for i in range(len(self.leaves)))
            for dst, size in zip(self.leaves, sizes):
                if src != dst and size:
                    outgoing, incoming = (dst, src) if self.phase == "combine" else (src, dst)
                    links[f"s{outgoing}"] += size
                    links[f"d{incoming}"] += size
        if self.ready:
            self.links = links
        return links


class Reservations:
    """Future non-contiguous intervals, so a distant pre-gate plan leaves a usable gap."""

    def __init__(self):
        self.intervals = collections.defaultdict(list)

    def add(self, resource, start, end):
        if end > start:
            bisect.insort(self.intervals[resource], (start, end))

    def expire(self, now):
        for key in list(self.intervals):
            remaining = [v for v in self.intervals[key] if v[1] > now]
            if remaining:
                self.intervals[key] = remaining
            else:
                del self.intervals[key]

    def earliest(self, ready, durations, deadline):
        start = ready
        while start <= deadline:
            after = start
            for key, length in durations.items():
                for a, b in self.intervals.get(key, ()):
                    if a >= start + length:
                        break
                    if b > start:
                        after = max(after, b)
            if after == start:
                return start
            start = after
        return None


class Service:
    """A process is either the centralized planner or a source/destination leaf proxy."""

    def __init__(self, role, leaf, center, nodes, gbps, epoch_us=200,
                 max_wait_ms=2, quota_ms=10, active_ms=1000):
        self.center, self.nodes = parse_endpoint(center), tuple(parse_endpoint(x) for x in nodes)
        if not self.nodes or len(set((self.center,) + self.nodes)) != len(self.nodes) + 1:
            raise ValueError("each service requires a distinct endpoint")
        if role not in ("center", "leaf") or not 0 <= leaf < len(self.nodes):
            raise ValueError("invalid controller role or leaf index")
        if not math.isfinite(gbps):
            raise ValueError("link capacity must be finite")
        self.central, self.leaf = role == "center", leaf
        self.addr = self.center if self.central else self.nodes[leaf]
        self.capacity = gbps * 1e9 / 8
        self.epoch = int(epoch_us * 1000)
        self.max_wait = int(max_wait_ms * 1e6)
        self.quota_ns, self.active_ns = int(quota_ms * 1e6), int(active_ms * 1e6)
        if min(self.capacity, self.epoch, self.max_wait, self.quota_ns, self.active_ns) <= 0:
            raise ValueError("positive rates and horizons required")
        self.pending, self.closed, self.reservations = {}, {}, Reservations()
        self.interests = collections.defaultdict(dict)
        self.demand_versions = {}
        self.grants, self.ingress, self.requests = {}, {}, {}
        self.last_alloc = (-1, 0)
        self.grant_versions = {}
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(self.addr)
            self.sock.setblocking(False)
        except BaseException:
            self.sock.close()
            raise

    def _send(self, addr, message):
        return send(self.sock, addr, message)

    def packet(self, m, addr, now):
        tag = m["t"]
        if tag == "hello":
            reply = {"t": "clock"}
            if self.central:
                reply.update(t="directory", nodes=self.nodes)
            if "sent" in m:
                reply.update(sent=m["sent"], received=now, reply=clock())
            self._send(addr, reply)
        elif tag == "forecast" and bool(m["pre"]) == self.central:
            rank, leaves = m["rank"], tuple(m["leaves"])
            if (not 0 < len(leaves) <= 256 or
                    not 0 <= rank < len(leaves) or min(leaves) < 0 or
                    max(leaves) >= len(self.nodes) or
                    not (0 < m["lead"] <= NS * 120) or not math.isfinite(m["loss"])):
                return
            phase, unit = m.get("phase"), m.get("row_bytes", 1)
            if self.central:
                payload = m["total"]
                if phase not in ("dispatch", "combine") or unit <= 0 or payload < 0 or payload % unit:
                    return
            else:
                payload = m["row"]
                if phase is not None or len(payload) != len(leaves) or min(payload) < 0:
                    return
            job, event = str(m["job"]), str(m["event"])
            key = (job, event)
            tx = m.get("planner_tx", now)
            if tx + m["lead"] <= now:
                return
            if key in self.closed or len(self.pending) >= 8192 and key not in self.pending:
                return
            e = self.pending.get(key)
            if e is None or e.version < m["version"]:
                e = self.pending[key] = Event(m["version"], now, leaves, phase, unit)
            if (e.version != m["version"] or e.leaves != leaves or rank in e.rows
                    or (e.phase, e.row_bytes) != (phase, unit)):
                return
            e.rows[rank] = (addr, m["nonce"], tx, m["lead"], payload)
            e.loss_sum += max(0.0, m["loss"]) / len(leaves)
            if e.ready:
                loss = e.loss_sum
                weight = (1.0 if self.central else 2.0) + loss / (.01 + loss)
                for link in e.traffic():
                    self.interests[link][job] = (now, weight)
        elif tag == "demand" and self.central and addr in self.nodes:
            for link, jobs in m["links"].items():
                for job, (age, w) in jobs.items():
                    version_key = (addr, link, job)
                    observed = m["serial"] - age
                    if not (0 <= age < self.active_ns and math.isfinite(w) and w > 0):
                        continue
                    if observed <= self.demand_versions.get(version_key, (-1,))[0]:
                        continue
                    self.demand_versions[version_key] = (observed, now)
                    if now - age > self.interests[link].get(job, (-1,))[0]:
                        self.interests[link][job] = (now - age, w)
        elif tag == "allocation" and addr == self.center:
            if m["serial"] <= self.last_alloc[0] and now - self.last_alloc[1] < self.active_ns:
                return
            self.last_alloc = (m["serial"], now)
            self.grants = {(link, job): (v, now) for link, jobs in m["rates"].items()
                           for job, v in jobs.items()}
        elif tag == "request" and not self.central and addr in self.nodes:
            # An advertised interest remains valid for several budgeting rounds.
            old = self.requests.get(addr)
            if old is None or old[3] < m["serial"]:
                self.requests[addr] = (now, set(m["jobs"]), m["candidates"], m["serial"])
        elif tag == "grant" and addr in self.nodes:
            leaf = self.nodes.index(addr)
            last = self.grant_versions.get(leaf, (-1, 0))
            if m["serial"] <= last[0] and now - last[1] < self.active_ns:
                return
            self.grant_versions[leaf] = (m["serial"], now)
            # A grant is the current snapshot for this destination. A fresh
            # revocation must take effect even if an older UDP reply arrives later.
            for job, dest in list(self.ingress):
                if dest == leaf and job not in m["rates"]:
                    del self.ingress[job, dest]
            for j, rate in m["rates"].items():
                self.ingress[j, leaf] = (rate, now, m["serial"])
            for job, name, version, delay in m["offers"]:
                e = self.pending.get((job, name))
                if e and e.version == version and (leaf not in e.offers or
                                                   e.offers[leaf][0] < m["serial"]):
                    e.offers[leaf] = (m["serial"], delay, now)
        elif tag == "reserved" and addr in (self.center,) + self.nodes:
            for k, length in m["durations"].items():
                if 0 < length <= NS * 120 and 0 <= m["offset"] <= NS * 120:
                    self.reservations.add(k, now + m["offset"], now + m["offset"] + length)

    def budget(self, now):
        """Refresh capacity shares and expire stale jobs and link reservations."""
        for link, jobs in list(self.interests.items()):
            for job, (last, _) in list(jobs.items()):
                if now - last >= self.active_ns:
                    del jobs[job]
            if not jobs:
                del self.interests[link]
        self.demand_versions = {k: v for k, v in self.demand_versions.items()
                                if now - v[1] < self.active_ns}
        if self.central:
            # Only jobs that use a directional link compete for its bandwidth.
            # Recently active jobs register saturated demand on their used links.
            rates = {}
            for link, jobs in self.interests.items():
                weights = {job: w for job, (_, w) in jobs.items()}
                rates[link] = shares(self.capacity, dict.fromkeys(jobs, self.capacity), weights)
            self.grants = {(link, job): (rate, now) for link, jobs in rates.items()
                           for job, rate in jobs.items()}
            for node in self.nodes:
                self._send(node, {"t": "allocation", "serial": now, "rates": rates})
        else:
            demands = {link: {job: (now - seen, w) for job, (seen, w) in jobs.items()}
                       for link, jobs in self.interests.items()}
            self._send(self.center, {"t": "demand", "serial": now, "links": demands})
            self.exchange_candidates(now)
        self.ingress = {k: v for k, v in self.ingress.items() if now - v[1] < self.quota_ns * 5}
        self.closed = {k: t for k, t in self.closed.items() if now < t}
        self.reservations.expire(now)

    def exchange_candidates(self, now):
        """Periodically advertise candidate events and match competing ingress requests."""
        by_leaf = collections.defaultdict(list)
        provisional = Reservations()
        for link, intervals in self.reservations.intervals.items():
            provisional.intervals[link] = list(intervals)
        candidates = self.candidates(now)
        for _, _, (job, name), e, links in candidates:
            source = {k: v for k, v in links.items() if k.startswith("s")}
            rates = {k: self.grants[k, job][0] for k in source if (k, job) in self.grants
                     and now - self.grants[k, job][1] < self.quota_ns * 5}
            if len(rates) != len(source):
                continue
            durations = self.durations(job, source, rates)
            slot = provisional.earliest(e.start, durations, e.start + self.max_wait)
            if slot is None:
                continue
            for k, length in durations.items():
                provisional.add(k, slot, slot + length)
            for k, size in links.items():
                if k[0] == "d":
                    by_leaf[int(k[1:])].append((job, name, e.version, e.start - now, size,
                                                now - e.first, slot - e.start))
        for leaf, node in enumerate(self.nodes):
            self._send(node, {"t": "request", "jobs": list(self.interests.get(f"d{leaf}", {})),
                              "serial": now, "candidates": by_leaf[leaf]})
        link = f"d{self.leaf}"
        provisional = Reservations()
        for k, intervals in self.reservations.intervals.items():
            provisional.intervals[k] = list(intervals)
        candidates = []
        for src, (stamp, jobs, bids, _) in list(self.requests.items()):
            if now - stamp > self.active_ns:
                del self.requests[src]
                continue
            for job, name, version, lead, size, age, source_delay in bids:
                at = stamp + lead
                if at > now:
                    candidates.append(((at + source_delay) // self.epoch, size / (1 + age / self.epoch),
                                       src, job, name, version, at, size, source_delay))
        offers = collections.defaultdict(list)
        for _, _, src, job, name, version, at, size, source_delay in sorted(candidates):
            grant = self.grants.get((link, job))
            if not grant or now - grant[1] >= self.quota_ns * 5:
                continue
            durations = self.durations(job, {link: size}, {link: grant[0]})
            slot = provisional.earliest(at + source_delay, durations, at + self.max_wait)
            if slot is not None:
                for k, length in durations.items():
                    provisional.add(k, slot, slot + length)
            offers[src].append((job, name, version, None if slot is None else slot - at))
        for src, (_, jobs, _, _) in self.requests.items():
            rates = {j: self.grants[link, j][0] for j in jobs if (link, j) in self.grants
                     and now - self.grants[link, j][1] < self.quota_ns * 5}
            self._send(src, {"t": "grant", "serial": now, "rates": rates, "offers": offers[src]})

    def durations(self, job, links, rates):
        # Physical link serialization and per-job per-link pacing are separate
        # constraints. Independent links may be used concurrently by one job.
        result = {k: math.ceil(NS * size / self.capacity) for k, size in links.items()}
        for k, size in links.items():
            result[f"{k}:job:{job}"] = math.ceil(NS * size / rates[k])
        return result

    def candidates(self, now):
        candidates = []
        for key, e in list(self.pending.items()):
            if now > e.deadline:
                del self.pending[key]
                self.closed[key] = now + self.active_ns
            elif e.ready:
                links = e.traffic()
                size = sum(links.values()) / 2
                # Order by predicted start epoch, then by size within that epoch.
                # Older post-gate candidates gain priority at the leaf.
                score = size if self.central else size / (1 + (now - e.first) / self.epoch)
                candidates.append((e.start // self.epoch, score, key, e, links))
        return sorted(candidates)

    def plan(self, now):
        """Commit against fresh source allocations and cached ingress quotas."""
        for _, _, key, e, links in self.candidates(now):
            job = key[0]
            rates = {}
            for k in links:
                grant = (self.ingress.get((job, int(k[1:]))) if
                         not self.central and k[0] == "d" else self.grants.get((k, job)))
                if grant is None or now - grant[1] >= self.quota_ns * 5 or grant[0] <= 0:
                    break
                rates[k] = grant[0]
            if len(rates) != len(links):
                continue
            durations = self.durations(job, links, rates)
            offsets = [delay for serial, delay, stamp in e.offers.values()
                       if now - stamp < self.quota_ns * 5]
            if None in offsets:
                continue
            release_floor = e.start + max(offsets, default=0)
            start = self.reservations.earliest(release_floor, durations, e.start + self.max_wait)
            if start is None:
                continue
            dispatch = clock()
            if dispatch >= e.deadline:
                continue
            for addr, nonce, tx, _, _ in e.rows.values():
                self._send(addr, {
                    "t": "release", "job": job, "event": key[1], "version": e.version,
                    "nonce": nonce, "wait": start > e.start, "delta": start - tx,
                })
            for k, length in durations.items():
                self.reservations.add(k, start, start + length)
            if links:
                message = {"t": "reserved", "offset": start - dispatch, "durations": durations}
                for peer in (self.center,) + self.nodes:
                    if peer != self.addr:
                        self._send(peer, message)
            del self.pending[key]
            self.closed[key] = now + self.active_ns

    def run(self, stop=None):
        next_plan = next_budget = 0
        try:
            while stop is None or not stop.is_set():
                now = clock()
                if now >= next_budget:
                    self.budget(now)
                    next_budget = now + self.quota_ns
                if now >= next_plan:
                    self.plan(now)
                    next_plan = now + self.epoch
                timeout = max(0, min(next_budget, next_plan) - clock()) / NS
                if select.select([self.sock], [], [], timeout)[0]:
                    try:
                        data, addr = self.sock.recvfrom(65535)
                        self.packet(json.loads(data), addr, clock())
                    except (KeyError, ValueError, TypeError, IndexError, OverflowError, OSError):
                        continue
        finally:
            self.sock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=("center", "leaf"))
    p.add_argument("--center", required=True, help="reachable private IPv4:port")
    p.add_argument("--nodes", required=True, help="comma-separated leaf endpoints in leaf ID order")
    p.add_argument("--leaf", type=int, default=0, help="this leaf's index in --nodes")
    p.add_argument("--gbps", type=float, required=True, help="shared-link capacity in Gbit/s")
    p.add_argument("--epoch-us", type=float, default=200)
    p.add_argument("--quota-ms", type=float, default=10)
    p.add_argument("--max-wait-ms", type=float, default=2)
    p.add_argument("--active-ms", type=float, default=1000)
    args = p.parse_args()
    service = Service(args.role, args.leaf, args.center, args.nodes.split(","),
                      args.gbps, args.epoch_us, args.max_wait_ms, args.quota_ms, args.active_ms)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    print(f"listening at {service.addr} as {args.role}", flush=True)
    try:
        service.run(stop)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
