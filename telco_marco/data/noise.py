"""Noise models for the synthetic incident generator.

Each noise model injects *misleading* or *degraded* signals (false alarms, KPI
jitter, stale events, dropped/duplicated alarms, clock skew) that test the
system's robustness against false-cause attribution and imperfect telemetry.
Pluggable via the IncidentGenerator(noise_model=...) argument.
"""
from __future__ import annotations

import random
from typing import List, Protocol, Sequence

from telco_marco.data.generator import Alarm, KpiPoint, LogLine
from telco_marco.data.network import NetworkTopology


class NoiseModel(Protocol):
    name: str

    def inject(self, inc, topo: NetworkTopology, rng: random.Random) -> None:
        """Add misleading evidence to the incident in place."""
        ...


class NoneNoise:
    """No noise at all — a clean incident (sanity baseline)."""
    name = "none"

    def inject(self, inc, topo, rng):
        pass


class EnvironmentNoise:
    """A few unrelated minor environment alarms (legacy default)."""
    name = "environment"

    def inject(self, inc, topo, rng):
        candidates = [n for n in topo.elements
                      if n not in {a.ne_id for a in inc.alarms}]
        rng.shuffle(candidates)
        for nid in candidates[:rng.randint(0, 3)]:
            ne = topo.elements[nid]
            inc.alarms.append(Alarm(
                f"ALM-N{rng.randint(10000,99999)}", nid, "EnvironmentWarning",
                "minor", rng.randint(0, 30), ne.domain))


class RedHerringHotspot:
    """A loud distractor: one node bursts with unrelated alarms to mimic a
    busy hotspot, tempting 'most-alarms' heuristics toward the wrong node."""
    name = "red_herring"

    def inject(self, inc, topo, rng):
        candidates = [n for n in topo.elements
                      if n not in {a.ne_id for a in inc.alarms}
                      and topo.elements[n].domain.value not in ("CORE",)]
        if not candidates:
            return
        hot = rng.choice(candidates)
        ne = topo.elements[hot]
        for b in range(rng.randint(4, 8)):
            inc.alarms.append(Alarm(
                f"ALM-R{rng.randint(10000,99999)}", hot, "HighTemperature",
                "minor", rng.randint(0, 25), ne.domain))
        inc.logs.append(LogLine(hot, "Temperature threshold exceeded", "WARN",
                                rng.randint(2, 28), ne.domain))


class KpiJitter:
    """Adds benign KPI fluctuations (below the anomaly threshold) at random
    nodes to test whether the KPI agent's threshold logic is robust."""
    name = "kpi_jitter"

    def inject(self, inc, topo, rng):
        candidates = [n for n in topo.elements
                      if n not in {k.ne_id for k in inc.kpis}]
        for nid in rng.sample(candidates, min(3, len(candidates))):
            ne = topo.elements[nid]
            base = rng.choice([99.0, 50.0])
            inc.kpis.append(KpiPoint(nid, "latency_ms", base, base + rng.uniform(-0.1, 0.1),
                                     rng.randint(5, 25), ne.domain))


class StaleAlarm:
    """Injects an old, pre-existing alarm (t<0 or very early) on an unrelated
    node to test whether temporal-precedence reasoning is fooled."""
    name = "stale_alarm"

    def inject(self, inc, topo, rng):
        candidates = [n for n in topo.elements
                      if n not in {a.ne_id for a in inc.alarms}]
        if not candidates:
            return
        stale = rng.choice(candidates)
        ne = topo.elements[stale]
        inc.alarms.append(Alarm(
            f"ALM-S{rng.randint(10000,99999)}", stale, "MaintenanceMode",
            "warning", rng.randint(-120, -60), ne.domain))


class DroppedAlarm:
    """Telemetry loss: randomly DROP a fraction of downstream (non-root) alarms.

    Simulates real FM pipelines where collectors lose events. Tests whether the
    system still localizes the root when some corroborating alarms are missing.
    The root alarm itself may also be dropped with low probability (the hardest
    case — see MissingRootAlarm for the guaranteed variant)."""
    name = "dropped_alarm"

    def __init__(self, drop_rate: float = 0.3):
        self.drop_rate = drop_rate

    def inject(self, inc, topo, rng):
        root = inc.ground_truth_root
        kept = []
        dropped = 0
        for a in inc.alarms:
            # never drop the root critical alarm here (keep it solvable);
            # MissingRootAlarm handles the guaranteed-loss case separately.
            if a.ne_id == root and a.severity in ("critical", "major"):
                kept.append(a)
                continue
            if rng.random() < self.drop_rate:
                dropped += 1
                continue
            kept.append(a)
        inc.alarms = kept
        inc.meta.setdefault("noise", []).append(f"dropped {dropped} alarms")


class DuplicateStorm:
    """Alarm flapping: DUPLICATE a burst of alarms (same NE re-fires many times)
    with slightly perturbed timestamps. Tests de-duplication / that the
    'most-alarms' signal is not trivially gamed by a flapping interface."""
    name = "duplicate_storm"

    def __init__(self, repeats: int = 6):
        self.repeats = repeats

    def inject(self, inc, topo, rng):
        if not inc.alarms:
            return
        # pick a NON-root alarm to amplify (a flapping downstream/unrelated NE)
        non_root = [a for a in inc.alarms if a.ne_id != inc.ground_truth_root]
        if not non_root:
            return
        victim = rng.choice(non_root)
        for r in range(self.repeats):
            inc.alarms.append(Alarm(
                f"ALM-D{rng.randint(10000,99999)}", victim.ne_id,
                victim.alarm_type, victim.severity,
                max(0, victim.t + rng.randint(-2, 4)), victim.domain))
        inc.meta.setdefault("noise", []).append(
            f"duplicate storm x{self.repeats} on {victim.ne_id}")


class ClockSkew:
    """Time desynchronization: shift timestamps on a subset of NEs by a random
    skew (+/- seconds). Tests temporal-precedence robustness when NE clocks are
    not perfectly synchronized (a real NTP problem in field networks)."""
    name = "clock_skew"

    def __init__(self, max_skew: int = 6):
        self.max_skew = max_skew

    def inject(self, inc, topo, rng):
        # choose a subset of NEs to skew (never the root, to keep precedence
        # meaningful but noisy on the periphery)
        skewed_nodes = {n for n in topo.elements
                        if n != inc.ground_truth_root and rng.random() < 0.4}
        per_node = {n: rng.randint(-self.max_skew, self.max_skew) for n in skewed_nodes}
        for a in inc.alarms:
            if a.ne_id in per_node:
                a.t = max(0, a.t + per_node[a.ne_id])
        inc.meta.setdefault("noise", []).append(
            f"clock skew on {len(skewed_nodes)} NEs (±{self.max_skew}s)")


class CompositeNoise:
    """Combines several noise models for harder, realistic incidents."""
    name = "composite"

    def __init__(self, models: Sequence[NoiseModel]):
        self.models = models

    def inject(self, inc, topo, rng):
        for m in self.models:
            m.inject(inc, topo, rng)


def default_noise_models() -> dict:
    return {
        "none": NoneNoise(),
        "environment": EnvironmentNoise(),
        "red_herring": RedHerringHotspot(),
        "kpi_jitter": KpiJitter(),
        "stale_alarm": StaleAlarm(),
        "dropped_alarm": DroppedAlarm(),
        "duplicate_storm": DuplicateStorm(),
        "clock_skew": ClockSkew(),
    }


def hard_composite() -> CompositeNoise:
    """The hardest realistic mix: distractors + degraded/lossy telemetry."""
    return CompositeNoise([
        RedHerringHotspot(), KpiJitter(), StaleAlarm(),
        DroppedAlarm(drop_rate=0.3), DuplicateStorm(repeats=6), ClockSkew(max_skew=6),
    ])
