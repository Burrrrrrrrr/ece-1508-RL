"""Train historical J on preselected, mature, complete account replays."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from ..core import ReplayAdapter, audit_episode, civil, load_frames, replay_events
from ..data import events_with_frames
from .panels import HistoricalPanels
from .probability import UnknownTerminal, validate_episode_weights
from .runtime import replay_episode


@dataclass(frozen=True)
class HistoricalDraw:
    """One sampled request. Repeated requests get distinct draw IDs and RNG streams."""

    draw_id: str
    request_id: str
    initial_asof: str
    opening_file: Path | str
    event_file: Path | str
    market_file: Path | str
    sessions: tuple[str, ...] = ()
    weight: float | str | None = None
    mature_at: str | None = None
    partition: str = 'train'


def _mass(draws):
    supplied = [d.weight for d in draws]
    if all(w is None for w in supplied):
        return validate_episode_weights([1] * len(draws))
    if any(w is None for w in supplied):
        raise ValueError('Specify a mass for every selected draw or use equal draw masses')
    return validate_episode_weights([1] * len(draws), supplied)


def train_historical(learner, ppo_batches, *, cutoff_exclusive, product_scales,
                     initial_batch=None, panels=None, seed=20261121, checkpoint=None):
    """Initialize (if needed) and perform one weighted MC PPO update per supplied batch.

    The caller supplies a frozen draw schedule, not outcomes. Inputs are
    HistoricalDraw objects or equivalent dictionaries. Each batch's declared
    masses sum to one. The last score and any later required label maturity
    must precede the exclusive fold cutoff. Restore a prior learner and omit
    initial_batch to continue with newly selected, complete batches.

    Call with a trusted scale register frozen for this training window and a
    learner initialized before the evaluation window. Each optional checkpoint
    replaces the previous checkpoint only after finishing the current batch.
    The returned log identifies draws, RNG streams, cash returns, thresholds
    and model versions. All money outcomes use fractional return on E0.
    """
    if initial_batch is None and learner.zeta is None:
        raise ValueError('A new learner requires an initial complete batch for critic and zeta')
    if initial_batch is not None and learner.zeta is not None:
        raise ValueError('A restored initialized learner must start with a PPO batch')
    if not learner.config['use_hold_control_variate']:
        raise ValueError('This paired training runner expects the historical HOLD control variate')
    cutoff = civil(cutoff_exclusive)
    if isinstance(product_scales, (str, Path)):
        registry = json.loads(Path(product_scales).read_text(encoding='utf-8-sig'))
        scale_cutoff = registry.get('F1_cutoff_exclusive')
        if scale_cutoff and civil(scale_cutoff) > cutoff:
            raise ValueError('Scale registry extends beyond the supplied training fold')
    panel_provider = HistoricalPanels(panels) if isinstance(panels, (str, Path)) else panels
    batches = [('critic_init', initial_batch)] if initial_batch is not None else []
    batches.extend(('ppo', batch) for batch in ppo_batches)
    if not batches:
        raise ValueError('No selected training batches')
    catalog, seen, schedule = {}, set(), []
    for kind, batch in batches:
        draws = [d if isinstance(d, HistoricalDraw) else HistoricalDraw(**d) for d in batch]
        weights = _mass(draws)
        size_key = 'initial_batch_size' if kind == 'critic_init' else 'batch_size'
        if learner.config.get(size_key) not in (None, len(draws)):
            raise ValueError(f'Draw count differs from registered {size_key}')
        entries = []
        for draw, weight in zip(draws, weights, strict=True):
            if (not draw.draw_id or draw.draw_id in seen or draw.partition != 'train'
                    or not str(draw.request_id).startswith('HDREQ1:train:')):
                raise ValueError(f'Expected a unique draw_id and training request: {draw.draw_id}')
            seen.add(draw.draw_id)
            opening_path = Path(draw.opening_file)
            if opening_path not in catalog:
                index = {}
                for f in load_frames(opening_path):
                    key = (f.request_id, civil(f.asof))
                    if key in index:
                        raise ValueError(f'Duplicate opening key in {opening_path}: {key}')
                    index[key] = f
                catalog[opening_path] = index
            opening = catalog[opening_path][(draw.request_id, civil(draw.initial_asof))]
            if not opening.metadata.get('score_at'):
                raise ValueError(f'Missing registered terminal for {draw.draw_id}')
            score_at = civil(opening.metadata['score_at'])
            mature_at = civil(draw.mature_at) if draw.mature_at else score_at
            if not civil(opening.asof) <= score_at <= mature_at < cutoff:
                raise ValueError(f'Unmatured selected training draw: {draw.draw_id}')
            entries.append((draw, weight, opening, mature_at))
        schedule.append((kind, entries))
    log = dict(seed=int(seed), cutoff_exclusive=cutoff.isoformat(), profile=learner.profile,
               learner_config=dict(learner.config), batches=[])
    for batch_no, (kind, entries) in enumerate(schedule):
        stage = kind if kind == 'critic_init' else f'train{learner.policy_version + 1}'
        versions = (learner.policy_version, learner.critic_version, learner.zeta_version)
        used_zeta = learner.zeta
        records, draw_log = [], []
        for index, (draw, weight, opening, mature_at) in enumerate(entries):
            # Both branches independently deserialize the same cash, books, lots
            # and dated reference information. HOLD has no policy observations.
            hold = replay_events(ReplayAdapter.from_frame(opening),
                                 events_with_frames(draw.event_file, draw.market_file))
            if not hold['complete'] or not (hold['score'] or {}).get('scorable'):
                raise UnknownTerminal(f'Paired HOLD terminal unknown: {draw.draw_id}')
            if not audit_episode(hold)['passed']:
                raise ValueError(f'HOLD ledger failed its audit: {draw.draw_id}')
            hold_return = str(hold['score']['return'])
            del hold
            # Include starting policy version for a resumed schedule.
            stream = np.random.SeedSequence([int(seed), versions[0], batch_no, index])
            action_seed = int(stream.generate_state(1, dtype=np.uint64)[0])
            record, replay = replay_episode(learner, ReplayAdapter.from_frame(opening),
                    events_with_frames(draw.event_file, draw.market_file), rollout_id=draw.draw_id,
                    seed=action_seed, product_scales=product_scales, panels=panel_provider, sessions=draw.sessions,
                    hold_return=hold_return, deterministic=False, phase=stage, episode_weight=weight)
            if not all(record[k] for k in ('on_policy_eligible','completed_episode','terminal_known','all_invariants')):
                raise UnknownTerminal(f'Selected J episode incomplete or unauditable: {draw.draw_id}')
            record['request_id'] = draw.request_id
            records.append(record)
            draw_log.append(dict(draw_id=draw.draw_id, request_id=draw.request_id, initial_asof=str(opening.asof),
                                 score_at=str(opening.metadata['score_at']), mature_at=mature_at.isoformat(),
                                 weight=weight, action_seed=action_seed, policy_return=record['return_value'],
                                 hold_return=hold_return, actor_decisions=len(record['result_inline']['learner_samples'])))
            del replay
        if versions != (learner.policy_version, learner.critic_version, learner.zeta_version) or used_zeta != learner.zeta:
            raise ValueError('Collector changed the frozen batch policy, critic or zeta')
        # Each record declares its own exact objective mass. The learner checks
        # versions and joint probabilities before updating; do not weight twice.
        result = learner.init_critic(records) if kind == 'critic_init' else learner.update_batch(records, stage)
        if checkpoint is not None:
            learner.checkpoint(checkpoint, stage)
        log['batches'].append(dict(stage=stage, draws=draw_log, collected_versions=versions,
                frozen_zeta=used_zeta, next_zeta=learner.zeta, next_policy_version=learner.policy_version,
                next_critic_version=learner.critic_version, actor_epochs=result.get('actor_epochs_completed',0),
                kl_stop=result.get('KL_stop_triggered',False)))
    return log
