"""Load exact historical decision inputs and run complete episodes from normalized exports."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from ..core.frames import civil, load_frames, _rows
from ..core.option_account import MissingInput
from ..core.replay import read_events
from .historical import historical_episode
from .learning import train_episodes


class HistoricalFrameIndex:
    """Index current-market templates by request and exact Shanghai decision time."""

    def __init__(self, frames):
        self.rows = {}
        for f in frames:
            key = f.request_id, civil(f.asof)
            if key in self.rows:
                raise ValueError(f"Ambiguous exact-time decision frame: {key}")
            self.rows[key] = f
        if not self.rows:
            raise ValueError("Empty historical decision input")

    @classmethod
    def from_file(cls, path, intake_path=None):
        return cls(load_frames(path, intake_path))

    def __call__(self, request_id, instant):
        key = request_id, civil(instant)
        try:
            return self.rows[key]
        except KeyError:
            raise MissingInput(f"No exact as-of decision frame for {key}") from None

    at = __call__


@dataclass(frozen=True)
class HistoricalEpisodeSource:
    initial: object
    frames: HistoricalFrameIndex
    event_path: Path
    packets: dict | None = None

    @classmethod
    def from_files(
        cls,
        frame_path,
        event_path,
        *,
        request_id,
        initial_asof,
        intake_path=None,
        initial_frame_file=None,
        initial_intake_path=None,
        packet_path=None,
    ):
        frames = HistoricalFrameIndex.from_file(frame_path, intake_path)
        initial_index = (
            HistoricalFrameIndex.from_file(initial_frame_file, initial_intake_path)
            if initial_frame_file is not None
            else frames
        )
        initial = initial_index(request_id, initial_asof)
        if (
            "market template" in str(initial.metadata.get("source", "")).lower()
            or initial.metadata.get("market_only") is True
        ):
            raise ValueError(
                "Opening account must come from the handoff export; supply initial_frame_file"
            )
        # A market file may start immediately after handoff. At handoff and
        # only there, use its own original simultaneous market evidence.
        frames.rows.setdefault((request_id, civil(initial_asof)), initial)
        event_path = Path(event_path)
        if not event_path.is_file():
            raise FileNotFoundError(event_path)
        packets = None
        if packet_path:
            packets = {}
            for p in _rows(Path(packet_path)):
                key = (p["request_id"], civil(p["asof"]))
                if key in packets:
                    raise ValueError(f"Duplicate C6 packet {key}")
                packets[key] = p
        return cls(initial, frames, event_path, packets)

    def rollout(self, controller, learner, *, deterministic=False, epsilon=0.1):
        def events():
            for e in read_events(self.event_path):
                if e.get("request_id", self.initial.request_id) != self.initial.request_id:
                    raise ValueError("Event tape crosses request identity")
                yield e

        def packet_at(request_id, at):
            key = (request_id, civil(at))
            if key not in self.packets:
                raise MissingInput(f"Missing prescribed C6 packet {key}")
            return self.packets[key]

        return historical_episode(
            self.initial,
            events(),
            self.frames,
            controller,
            learner,
            deterministic=deterministic,
            epsilon=epsilon,
            packet_at=packet_at if self.packets is not None else None,
        )


def train_historical(
    controller,
    learner,
    sources,
    weights,
    *,
    training_cutoff,
    seed,
    batches,
    episodes_per_batch,
    alpha=0.95,
    beta=1.0,
    batch_size=128,
    steps=4,
):
    """q-sample eligible training requests; initialize zeta on a separate unupdated batch.

    sources is a sequence of HistoricalEpisodeSource; each occurrence replays
    a new account from its own initial frame. An accounting failure propagates.
    """
    q = np.asarray(weights, float)
    if (
        q.shape != (len(sources),)
        or not len(sources)
        or not np.isfinite(q).all()
        or np.any(q <= 0)
        or batches < 1
        or episodes_per_batch < 1
        or not 0 < alpha < 1
        or beta < 0
    ):
        raise ValueError("Invalid H historical pool, weights, or training budget")
    cutoff = civil(training_cutoff)
    ids = set()
    for src in sources:
        frame = src.initial
        if frame.request_id in ids:
            raise ValueError("One handoff per request required")
        ids.add(frame.request_id)
        partition = frame.metadata.get("partition")
        if not (partition == "train" or (partition is None and ":train:" in frame.request_id)):
            raise ValueError(f"Nontraining request {frame.request_id}")
        if not frame.metadata.get("score_at") or civil(frame.metadata["score_at"]) > cutoff:
            raise ValueError(f"Request unmatured by training cutoff: {frame.request_id}")
    q = q / q.sum()
    rng = np.random.default_rng(seed)
    draws = []

    def collect(model, b, i):
        j = int(rng.choice(len(sources), p=q))
        src = sources[j]
        eps = 0.35 - 0.30 * max(0, b) / max(1, batches - 1)
        episode, run = src.rollout(controller, model, deterministic=False, epsilon=eps)
        draws.append(
            dict(
                request_id=src.initial.request_id,
                batch=b,
                draw=i,
                q=float(q[j]),
                estimator_weight=1 / episodes_per_batch,
                terminal_return=episode.net_return,
                decisions=len(episode.decisions),
                scorable=run["score"]["scorable"],
            )
        )
        return episode

    pilot = [collect(learner, -1, i).net_return for i in range(episodes_per_batch)]
    zeta = float(np.quantile(-np.asarray(pilot), alpha, method="inverted_cdf"))
    batches_log = train_episodes(
        learner,
        collect,
        batches=batches,
        episodes_per_batch=episodes_per_batch,
        initial_zeta=zeta,
        beta=beta,
        alpha=alpha,
        batch_size=batch_size,
        steps=steps,
    )
    return dict(initial_zeta=zeta, batches=batches_log, draws=draws)
