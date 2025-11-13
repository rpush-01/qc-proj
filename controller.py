import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Optional, Protocol, Iterable

Tick = int
NodeId = str
EdgeId = str
Path = List[NodeId]

# --------------------------
# Interfaces the controller expects
# --------------------------

class LinkProvider(Protocol):
    async def path_fidelity(self, path: Path) -> float: ...
    async def attempt_bell_pair(self, u: NodeId, v: NodeId, tick: Tick) -> bool: ...
    async def reserve_slots(self, reservations: List[Tuple[NodeId, NodeId, Tick]]) -> None: ...

class MemoryProvider(Protocol):
    def capacity(self, node: NodeId) -> int: ...
    def occupied(self, node: NodeId) -> int: ...
    def dephase_tick(self, node: NodeId, tick: Tick) -> None: ...

class QECProvider(Protocol):
    def code_distance(self, node: NodeId) -> int: ...
    def cycle_time(self, node: NodeId) -> int: ...
    def decoder_latency(self, node: NodeId) -> int: ...
    def window_open(self, node: NodeId, tick: Tick) -> bool: ...

class Agent(Protocol):
    node_id: NodeId
    async def allocate_memory(self, tick: Tick, slots: int) -> bool: ...
    async def free_memory(self, tick: Tick, slots: int) -> None: ...
    async def execute_gate(self, tick: Tick, edge_id: EdgeId, path: Path) -> bool: ...
    async def notify(self, tick: Tick, msg: str) -> None: ...

# --------------------------
# Workload model
# --------------------------

@dataclass
class WorkEdge:
    edge_id: EdgeId
    src: NodeId
    dst: NodeId
    path: Path                 # path including src and dst
    required_fidelity: float   # SLO: must meet or exceed
    latest_start: Tick         # SLO: do not start after this tick
    d: int                     # code distance descriptor
    tau_d: int                 # decoder latency descriptor

    # runtime state
    scheduled_at: Optional[Tick] = None
    completed_at: Optional[Tick] = None
    status: str = "pending"    # pending | scheduled | running | done | failed

@dataclass
class ControllerConfig:
    tick_ms: int = 10
    horizon_cycles: int = 2
    alpha: float = 1.0         # weight on 1 - fidelity
    beta: float = 0.1          # weight on latency

# --------------------------
# Logging
# --------------------------

@dataclass
class EventLog:
    rows: List[Dict] = field(default_factory=list)
    def log(self, **kv) -> None:
        self.rows.append(kv)

# --------------------------
# Controller
# --------------------------

class Controller:
    def __init__(
        self,
        cfg: ControllerConfig,
        agents: Dict[NodeId, Agent],
        links: LinkProvider,
        memory: MemoryProvider,
        qec: QECProvider,
    ):
        self.cfg = cfg
        self.agents = agents
        self.links = links
        self.memory = memory
        self.qec = qec

        self.tick: Tick = 0
        self.edges: Dict[EdgeId, WorkEdge] = {}
        self.log = EventLog()

        # simple running estimates per link pair -> success prob / fidelity
        self._hist_fid: Dict[Tuple[NodeId, NodeId], float] = {}
        self._hist_count: Dict[Tuple[NodeId, NodeId], int] = {}

        # scheduling buffers for the next horizon
        self._reservations: List[Tuple[NodeId, NodeId, Tick]] = []

    # ------------- public API -------------

    def submit_edges(self, edges: Iterable[WorkEdge]) -> None:
        for e in edges:
            self.edges[e.edge_id] = e
            self.log.log(tick=self.tick, event="submit_edge", edge=e.edge_id)

    async def run(self, max_ticks: int = 10_000) -> None:
        tick_ms = self.cfg.tick_ms
        start = time.time()
        for t in range(max_ticks):
            self.tick = t
            await self._tick()
            await asyncio.sleep(tick_ms / 1000.0)
            if self._all_done():
                break
        self.log.log(
            tick=self.tick,
            event="finished",
            wall_seconds=round(time.time() - start, 3),
        )

    # ------------- tick loop -------------

    async def _tick(self) -> None:
        # advance memory noise
        for node in self.agents.keys():
            self.memory.dephase_tick(node, self.tick)

        # two-stage scheduler
        await self._predictive_stage()
        await self._reactive_stage()

    def _all_done(self) -> bool:
        return all(e.status in ("done", "failed") for e in self.edges.values())

    # ------------- scheduler: predictive -------------

    async def _predictive_stage(self) -> None:
        """
        Produce tentative reservations over the next few cycles by smoothing recent path fidelities.
        """
        self._reservations.clear()
        horizon_ticks = self._horizon_ticks()

        for e in self._pending_edges():
            # check whether path has QEC window overlaps in horizon
            candidate_starts = self._feasible_starts(e, horizon_ticks)
            if not candidate_starts:
                continue

            # pick earliest feasible that is also before latest start
            start_tick = min(candidate_starts)
            if start_tick > e.latest_start:
                continue

            # reserve adjacent pairs along the path at start_tick
            for u, v in zip(e.path, e.path[1:]):
                self._reservations.append((u, v, start_tick))

        # notify link provider so it can pre-allocate attempt slots
        await self.links.reserve_slots(self._reservations)

    # ------------- scheduler: reactive -------------

    async def _reactive_stage(self) -> None:
        """
        For current tick, try to start any edge whose earliest feasible time is now.
        Resolve conflicts greedily by earliest latest-start and shortest path.
        """
        candidates: List[WorkEdge] = []
        for e in self._pending_edges():
            if self._is_feasible_now(e):
                candidates.append(e)

        # sort by tightness of deadline, then path length
        candidates.sort(key=lambda e: (e.latest_start - self.tick, len(e.path)))

        for e in candidates:
            ok = await self._try_start_edge(e)
            if not ok:
                # could not start, leave pending
                continue

    # ------------- helpers -------------

    def _pending_edges(self) -> List[WorkEdge]:
        return [e for e in self.edges.values() if e.status == "pending"]

    def _horizon_ticks(self) -> int:
        # convert cycles to ticks: take max cycle among nodes on any path
        max_tc = 1
        for node in self.agents.keys():
            max_tc = max(max_tc, self.qec.cycle_time(node))
        return self.cfg.horizon_cycles * max_tc

    def _feasible_starts(self, e: WorkEdge, horizon_ticks: int) -> List[Tick]:
        starts: List[Tick] = []
        tc = self.qec.cycle_time(e.src)
        # step through ticks at cycle boundaries up to horizon
        for dt in range(0, horizon_ticks + 1, tc):
            t0 = self.tick + dt
            if self._qec_windows_overlap(e.path, t0) and self._memory_ok(e, t0):
                starts.append(t0)
        return starts

    def _is_feasible_now(self, e: WorkEdge) -> bool:
        if self.tick > e.latest_start:
            # mark failed due to deadline
            e.status = "failed"
            self.log.log(tick=self.tick, event="deadline_fail", edge=e.edge_id)
            return False
        return self._qec_windows_overlap(e.path, self.tick) and self._memory_ok(e, self.tick)

    def _qec_windows_overlap(self, path: Path, tick: Tick) -> bool:
        # simple condition: all nodes along path must be inside window at tick
        return all(self.qec.window_open(node, tick) for node in path)

    def _memory_ok(self, e: WorkEdge, tick: Tick) -> bool:
        # example policy: require at least 1 free slot per intermediate node
        for node in e.path[1:-1]:
            cap = self.memory.capacity(node)
            occ = self.memory.occupied(node)
            if occ + 1 > cap:
                return False
        return True

    async def _try_start_edge(self, e: WorkEdge) -> bool:
        # gate start decision: try to establish Bell pairs along the path now
        # attempt entanglement sequentially along edges for simplicity
        ok = True
        pairs_attempted = 0
        for u, v in zip(e.path, e.path[1:]):
            done = await self.links.attempt_bell_pair(u, v, self.tick)
            pairs_attempted += 1
            if not done:
                ok = False
                break

        if not ok:
            # record miss and update history with low fidelity
            self._update_path_history(e.path, fid=0.0)
            self.log.log(
                tick=self.tick, event="attempt_fail", edge=e.edge_id, pairs=pairs_attempted
            )
            return False

        # check predicted path fidelity against requirement
        pfid = await self.links.path_fidelity(e.path)
        self._update_path_history(e.path, fid=pfid)

        if pfid + 1e-9 < e.required_fidelity:
            self.log.log(
                tick=self.tick,
                event="fidelity_reject",
                edge=e.edge_id,
                pfid=pfid,
                required=e.required_fidelity,
            )
            return False

        # allocate memory along intermediate nodes
        for node in e.path[1:-1]:
            ok_mem = await self.agents[node].allocate_memory(self.tick, 1)
            if not ok_mem:
                self.log.log(tick=self.tick, event="mem_reject", edge=e.edge_id, node=node)
                return False

        # start gate execution at dst agent for simplicity
        e.status = "running"
        e.scheduled_at = self.tick
        started = await self.agents[e.dst].execute_gate(self.tick, e.edge_id, e.path)

        if started:
            e.status = "done"
            e.completed_at = self.tick + self.qec.decoder_latency(e.dst)
            self.log.log(
                tick=self.tick,
                event="edge_done",
                edge=e.edge_id,
                path="->".join(e.path),
                pfid=pfid,
                latency=self.qec.decoder_latency(e.dst),
            )
            # free memory
            for node in e.path[1:-1]:
                await self.agents[node].free_memory(self.tick, 1)
            return True
        else:
            e.status = "failed"
            self.log.log(tick=self.tick, event="exec_fail", edge=e.edge_id)
            return False

    def _update_path_history(self, path: Path, fid: float) -> None:
        for u, v in zip(path, path[1:]):
            key = (u, v)
            c = self._hist_count.get(key, 0)
            m = self._hist_fid.get(key, 0.0)
            new = (m * c + fid) / max(1, c + 1)
            self._hist_fid[key] = new
            self._hist_count[key] = c + 1

class Links:
    def __init__(self, p_succ: float = 0.4, base_fid: float = 0.92):
        self.p = p_succ
        self.base = base_fid

    async def path_fidelity(self, path: Path) -> float:
        hops = max(1, len(path) - 1)
        # simple multiplicative fidelity decay
        return self.base ** hops

    async def attempt_bell_pair(self, u: NodeId, v: NodeId, tick: Tick) -> bool:
        await asyncio.sleep(0)
        return random.random() < self.p

    async def reserve_slots(self, reservations: List[Tuple[NodeId, NodeId, Tick]]) -> None:
        await asyncio.sleep(0)
        # no-op

class Memory:
    def __init__(self, cap: int = 4):
        self._cap = cap
        self._occ: Dict[NodeId, int] = {}

    def capacity(self, node: NodeId) -> int:
        return self._cap

    def occupied(self, node: NodeId) -> int:
        return self._occ.get(node, 0)

    def dephase_tick(self, node: NodeId, tick: Tick) -> None:
        return

    async def allocate(self, node: NodeId, slots: int) -> bool:
        occ = self._occ.get(node, 0)
        if occ + slots <= self._cap:
            self._occ[node] = occ + slots
            return True
        return False

    async def free(self, node: NodeId, slots: int) -> None:
        self._occ[node] = max(0, self._occ.get(node, 0) - slots)

class QEC:
    def __init__(self, d: int = 3, T_c: int = 10, tau_d: int = 3):
        self._d = d
        self._Tc = T_c
        self._tau = tau_d

    def code_distance(self, node: NodeId) -> int:
        return self._d

    def cycle_time(self, node: NodeId) -> int:
        return self._Tc

    def decoder_latency(self, node: NodeId) -> int:
        return self._tau

    def window_open(self, node: NodeId, tick: Tick) -> bool:
        # open for first half of each cycle
        return (tick % self._Tc) < (self._Tc // 2)

class NodeAgent:
    def __init__(self, node_id: NodeId, mem: Memory):
        self.node_id = node_id
        self.mem = mem

    async def allocate_memory(self, tick: Tick, slots: int) -> bool:
        return await self.mem.allocate(self.node_id, slots)

    async def free_memory(self, tick: Tick, slots: int) -> None:
        await self.mem.free(self.node_id, slots)

    async def execute_gate(self, tick: Tick, edge_id: EdgeId, path: Path) -> bool:
        await asyncio.sleep(0)
        return True

    async def notify(self, tick: Tick, msg: str) -> None:
        await asyncio.sleep(0)



async def main():
    nodes = ["A", "B", "C", "D"]
    mem = Memory(cap=4)
    agents: Dict[NodeId, Agent] = {n: NodeAgent(n, mem) for n in nodes}

    links = Links(p_succ=0.4, base_fid=0.93)
    qec = QEC(d=3, T_c=10, tau_d=3)
    cfg = ControllerConfig(tick_ms=5, horizon_cycles=2, alpha=1.0, beta=0.1)

    ctrl = Controller(cfg, agents, links, mem, qec)

    # two sample edges on a 2x2 path
    e1 = WorkEdge(
        edge_id="e1",
        src="A",
        dst="C",
        path=["A", "B", "C"],
        required_fidelity=0.80,
        latest_start=200,
        d=3,
        tau_d=3,
    )
    e2 = WorkEdge(
        edge_id="e2",
        src="B",
        dst="D",
        path=["B", "C", "D"],
        required_fidelity=0.80,
        latest_start=200,
        d=3,
        tau_d=3,
    )

    ctrl.submit_edges([e1, e2])
    await ctrl.run(max_ticks=500)

    # print a small summary
    done = [e for e in ctrl.edges.values() if e.status == "done"]
    failed = [e for e in ctrl.edges.values() if e.status == "failed"]
    print(f"Completed: {len(done)}  Failed: {len(failed)}  Final tick: {ctrl.tick}")
    # You can also export ctrl.log.rows to CSV for analysis.

if __name__ == "__main__":
    asyncio.run(main())