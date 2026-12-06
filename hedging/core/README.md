# Historical inputs and execution for J and H

This package starts after the original external request has built a position. J and H can read the same point-in-time market inputs, send integer orders against the same contract book, and have the same ledger account for every fill. A return exists only after the account reaches its registered scoring time and the remaining liabilities can be valued.

## Historical replay inputs

Copy the three .jsonl.gz files listed below from the local source delivery into hedging/core/examples/ before running the historical examples.

| File in `examples/` | What it contains |
|---|---|
| `historical_frames.jsonl.gz` | 13 approved, distinct historical initial accounts with dated contract terms, source tick identifiers, bid/ask, depth, one-lot risks and shocked mark changes, original cash, due fees, margin, and remaining inventory. The seven ETF product IDs represented are 159915, 159919, 510050, 510300, 510500, 588000 and 588080. |
| `588080_20240314_events.jsonl.gz` | One complete same-day tape for request `HDREQ1:train:588080:H00:20240314:00011`. Across 8,941 timestamp batches it contains 12,364 observed contract updates, the actual handoff at 10:14:02 Shanghai time, the lunch break, risk and policy clocks, the 14:50 mandatory exit, and the 14:55 score. No orders or strategy outcomes are included. |
| `588080_20240314_market_frames.jsonl.gz` | Archived C1 market inputs assembled at 13 of the 38 five-minute decision opportunities for that request. The event tape retains all 38 opportunities. An unavailable decision input preserves the account and records the reason. |

The event file uses the original source timestamp as the observable research time. Duplicate same-contract/time rows are coalesced. Conflicting rows or excluded quality flags invalidate the current quote instead of substituting an earlier quote. A quote with one unavailable side retains its other valid side. The short demonstration is a training-period input extract and contains no independent evaluation sample.

## Load a snapshot or an event tape

```python
from pathlib import Path
from hedging.core import (DecisionAction, ReplayAdapter, audit_episode, civil, load_frames,
                          read_events, rebase_frame, replay_events)

examples = Path("hedging/core/examples")
initial = next(f for f in load_frames(examples / "historical_frames.jsonl.gz")
               if f.request_id == "HDREQ1:train:588080:H00:20240314:00011")
inputs = {(f.request_id, civil(f.asof)): f for f in
          load_frames(examples / "588080_20240314_market_frames.jsonl.gz")}

def observe(adapter, event):
    key = initial.request_id, civil(event["at"])
    return rebase_frame(adapter, dict(event, market_frame=inputs.get(key)))

def hold(frame):
    return DecisionAction()

adapter = ReplayAdapter.from_frame(initial)
# Run explicitly when a historical replay is wanted. Importing the package only
# defines the interface. Substitute the J or H callback for hold.
result = replay_events(adapter, read_events(examples / "588080_20240314_events.jsonl.gz"),
                       frame_builder=observe, policy=hold)
checks = audit_episode(result)
```

`frame.assembled["snapshot"]` carries the original solver layout. In the archived numerical assembly, each scenario-matrix column is the shocked loss of **one long lot**, divided by initial capital. The current portfolio loss is obtained by multiplying those columns by its signed holdings. `rebase_frame` checks the time and raw price/risk lineage, then derives eligible actions, holdings, cash, reserve, margin and book consumption from the live ledger. Missing coverage for a newly held leg stops that decision. A saved account from another policy is never a state transition.

`load_frames(path, intake_path)` also accepts the workbench's `historical_assembled_inputs.json` with `account_inputs.jsonl`, or a native `decisions/*.json.gz` record. A solver-only row can be read for inspection; executing from it requires the corresponding account evidence. Many intraday traces omit pending-order details and the historical loss latch. Use `frame.with_account(live_account)` at that exact timestamp. A fresh initial account can be created from a registered snapshot that explicitly proves it has no pending orders, freezes, registrations or restricted inventory. The bundled initial frames meet those conditions.

## Preview, execute, score

- `preview(frame, [OrderIntent(cid, action, lots)], close_only=False)` and `preview_signed(frame, [(cid, signed_lots)], mode="ordinary")` run on independent copies. A query uses only the currently observed market and dated rules, even during its hypothetical one-second activation. It returns admissibility, rejection reasons, spread/fees/impact combined, cash, margin, available cash and reserve. A preview is a price-and-funding estimate. The actual later price comes from the event tape.
- `DecisionAction(intents=(...), close_only=False)` sends a sequence. The next dependent leg waits until the previous one is fully filled. A rejected leg or a predecessor cancelled with a remainder stops the rest of that sequence. There can be several live sequences. One action can therefore produce multiple order events and fewer confirmed fills than requested.
- `ReplayAdapter.advance` applies the causal quote and funding updates, processes eligible orders in arrival order, and then confirms requested cancellations. A raw tick can qualify for at most 300 seconds inside its own continuous session. The account consumes displayed liquidity by contract, side and tick ID. Fees are charged on actual lots; cumulative, fen-rounded square-root marginal impact makes splitting a fill at the same unchanged book cost-consistent. The unchanged lower-level ledger also accepts explicitly sized partial fills, posted fee events and externally confirmed registration changes.
- The dated historical rule tables include the approved ETF research clearing-fee assumption, historical exchange handling and the research commission of CNY 1 per ETF contract or CNY 5 per index contract. Margin is a cash-usage restriction. Normal orders must pass the 50% cap and dynamic disposal-reserve checks. The ordinary reserve is the larger of the disposal calculation and 5% of initial capital. The account receives no external cash.
- The event host supplies risk checkpoints, actual sessions and opportunity clocks. The sample uses natural-minute risk checks and five-minute opportunities measured from its handoff. Risk is reviewed on fills and funding changes as well. A funding shortfall, reserve shortfall or latched 10% loss transfers control to disposal. The exit pump requests cancellation of ordinary orders, buys back shorts and keeps their same-type protective legs until the corresponding short is gone. Actual closes wait for observable qualifying quotes and available funds.
- The file-based driver supports dated `margin_records` plus `margin_known_at`. A frozen one-lot reference cannot be reused for a new day. Use `MarginTimeline` for opening and maintenance transitions, including the option settlement or labelled ETF proxy used in the original work. Supply corporate actions in the event stream using the format below. The decision scheduler applies the original P5 version migration and E4 announcement/effect schedule before updating the book or filling old orders.
- `terminal_score()` keeps open positions and records the latest eligible liquidation reference, unpaid fees, estimated impact and whether a stale side was required. Missing price, depth or fee evidence leaves the value unscorable. `audit_episode(result)` independently reconciles submitted-order activation, signed premiums, all executed fees and impact, remaining cash, open inventory signs and the flat-account terminal cash identity.

## Historical corporate actions

The input key `contract_adjustments` takes a list of dated events. Each event identifies `event_id`, `product_id`, `known_at`, `effective_at`, `known_at_basis`, `affected_contract_ids` and `rows`. For each row provide `contract_id`, `old_contract`, `new_contract`, `source_ids` and `mapping_basis`. Both contract objects have fields `contract_id, product, option_type, strike, multiplier, tick_size, expiry`. Give money and term coefficients as decimal strings. The historical adapter supports same-ID, same-expiry strike/multiplier transitions and preserves the number of outstanding contracts. Preserve the source's available-time assumption and identifiable source IDs.

A complete example is `examples/159919_20200914_adjustment.json`, projected from the original verified two-contract record for the 159919 ETF adjustment. For example, call 90000181 went from strike 3.2 and multiplier 10,000 to strike 3.098 and multiplier 10,330. The registered effective boundary was midnight and the original research availability proxy was 09:30 on September 14, 2020. The file documents this separate event. It does not intersect the March 2024 example episode.

The upstream scheduler must emit a clock event at each effective boundary and usable announcement time. A still-unavailable notice can be represented at effectiveness with its ID, effective time, identified affected contracts, and empty rows. On publication, the same event ID may gain the concrete mapping and its known-at evidence. The adapter quarantines affected contracts at effectiveness, removes old price/cost anchors and book consumption, suspends affected pending orders, and records explicit cancellation before releasing their freezes. Once fully known, the migration updates the terms without injecting cash or changing gross quantities. Pre-effective late ticks remain inadmissible, and old short-margin references cannot cover a newly adjusted liability. Outstanding obligations with unresolved evidence remain in the ledger.

Supply `adjusted_margin_records` as a mapping of contract ID to original `MarginTimeline` record lists. A usable row includes its current contract's `effective_terms_from`, trading day, opening/maintenance phase, `active_from`, `known_at`, status, option and underlying references, rule version and formula. Phase changes take precedence according to the original timeline. Cash alone cannot fill a missing reference. The returned `adjustments` list records the observed transition, quarantine and cancellation events.

## Original sources and scope

The portable account comes from `hd_funding_account_20261001/account/option_account.py` and the historical funding tables from that same stage. The shared-copy account and causal maintenance timeline come from `hd_episode_replay_20261002`. The covered-short guard follows `hd_j_intervention_mechanisms_20261120/covered_components.py` and requires an eligible compatible long core plus a sourced, positive short-margin coefficient. No hypothetical portfolio-margin discount is applied.

The extracted inputs come from `hd_c7_5_j_continuous_20261116`, `hd_c7_5_j_intake_20261116`, the entry handoffs in `hd_c7_binding_entry_relaxed_20261007`, and the bounded replay cache, decision archive and session manifest in `hd_c7_5_j_episode_wiring_20261120`. The original 52-trajectory scheduler, original C6 feature emissions, larger historical archives and workbench-specific high-speed implementations belong to the historical workflow. The portable event scheduler covers the documented option-only event interface, with explicit external input needed to extend it to additional dates and products.

To reproduce the packaged projections from a complete workbench, use its parquet-compatible environment (the original accepts PyArrow 25). From the package root run `python -m hedging.core.export_history PATH_TO_WORKBENCH OUTPUT_DIRECTORY`. The exporter reads the request/account registry, point-in-time inputs and authorized local parquet. It never takes a trading action.
