# CR-PPO-Lab

Offline RL experimentation, PPO stabilization, constrained behavior cloning, and paired evaluation harness for real-time 1v1 spatial card-strategy games.

> **Project scope & provenance:** This repository documents personal offline RL research and engineering experiments built on top of an existing local simulation sandbox baseline and an open pretrained recurrent actor-critic checkpoint. It is strictly for personal offline research, evaluation, and ablation studies—no game binaries, third-party assets, private server connectors, or model weights are included.

## Why this lab exists

Fine-tuning a strong pretrained recurrent RL policy in a real-time tactical strategy environment fails in subtle ways that standard scalar reward curves hide:

- **Small-batch PPO drift:** Fine-tuning on 16-game batches degrades win rate (`25W–39L`, `-6.24%` net tower HP vs baseline) even when Step-0 log-prob parity holds (`max |Δlogp| = 2e-6`).
- **Action-head interference:** Unconstrained imitation updates shift the `WAIT` vs `ACT` prior (`P(ACT|s)`), breaking elixir pacing and triggering idle stalls.
- **Unreliable evaluation:** Unpaired self-play or single-seed checks easily confuse matchup/seat variance for real gains.
- **Observation & latency gaps:** Real-time execution bottlenecks (inference interval vs 4 Hz decision ticks, missing `next_card` lookahead slot) look like "bad policy" unless isolated from model weights.

`CR-PPO-Lab` focuses on reproducible offline diagnostics, strict pre-registered evaluation protocols, and targeted policy-head interventions—all runnable locally on Apple Silicon (MPS).

## Architecture Overview

```
Local 20 Hz Simulation Sandbox (offline replay & vectorized rollout)
        │
        ▼  4 Hz decision snapshots (32x18 spatial grid + entity/hand/ability state)
Recurrent Actor-Critic Policy (Spatial CNN + Entity Transformer + LSTM)
   ├── Card / Wait / Ability Head  (7-way discrete: WAIT, 4 hand slots, 2 ability slots)
   ├── Conditional Placement Head  (FiLM + skip conv -> place_conv -> 32x18 logits)
   └── Value Head (privileged critic optional during offline PPO)
        │
        ▼
Offline Pipelines
   ├── 1. Large-Batch Recurrent PPO (BPTT-32, >=48k steps/update, Batch-1 parity gate)
   ├── 2. Frozen-Backbone Conditional Placement BC (train place_conv only, 281/285 SHA-256 frozen)
   ├── 3. Paired Swap-Seat / Swap-Deck Evaluation (dev64 / dev128 + cluster bootstrap 95% CI)
   └── 4. Behavioral Telemetry & Two-Slot Ability Opportunity Auditor
```

See [docs/architecture_and_methodology.md](docs/architecture_and_methodology.md) for pipeline details and [docs/experiments_summary.md](docs/experiments_summary.md) for full numerical breakdowns.

## Key Engineering Results

### 1. Eliminating Small-Batch Recurrent PPO Collapse (Apple Silicon MPS)

We diagnosed small-batch gradient noise in recurrent PPO fine-tuning and built a multi-round accumulation pipeline (`>= 48,384` valid learner steps per update across 80 rollout games, 32-step BPTT chunks, zero padding leakage into policy masks, linear-to-constant LR warmup `2e-6 -> 6e-6`, KL anchor `0.03`).

- **Batch-1 pre-update verification gate:** `58,318 / 58,318` valid playable steps checked, `0` padded steps leaked, `max |Δlogp| = 1.24e-5` (threshold `< 1e-4`).
- **Training stability (8 updates, 640 games, ~460k steps):** Critic explained variance stayed `0.931–0.948`; PPO clip fraction stayed `0.0000–0.0007`; internal 80-game check recovered from small-batch collapse (`25W–39L`) to `41W–39L` (`+1.10%` net tower HP).
- **Pre-registered 128-game paired evaluation (swap-seat & swap-deck, zero cherry-picking):**
  - Set A (64g): `38W–0D–26L` (`59.38%`, `+4.37%` HP, `4/4` behavior gates passed)
  - Set B (64g): `30W–0D–34L` (`46.88%`, `-1.59%` HP, `3/4` behavior gates passed)
  - Combined (128g): `68W–0D–60L` (`53.12%`, `+1.39%` HP, swap-group bootstrap 95% CI `[42.97%, 63.28%]`)
  - **Outcome:** Collapse eliminated, but **did not promote** because combined `CI95` lower bound did not exceed `50%` under the pre-registered bar.

### 2. Strictly Frozen-Backbone Conditional Placement Head Adaptation

To improve spatial micro-placement without disturbing card selection or pacing, we isolated ONLY the 4 final spatial convolution tensors (`place_conv`, `110,721` params) and froze all other **281/285** persistent tensors (backbone, entity attention, LSTM, BatchNorm stats, value head, and card/wait head).

- **Data isolation & caching:** 640 train / 320 holdout games strictly disjoint by battle ID (`0` overlap), 10,240 round-robin plays cached as FP32 pre-head activations (`max_legal_logit_abs_diff = 3.815e-6` before step 1).
- **Optimization:** 160 AdamW steps (`batch=64`, `lr=1e-4`), loss `CE(G_0.7, r) + 1.0 * KL(r || r_ref)` normalized strictly over legal tiles.
- **Post-reload integrity:** `281 / 281` frozen tensors verified bit-exact SHA-256 after `strict=True` disk reload; `0 / 292,630` held-out live frames changed top-1 action selection. *(Bonus hardware finding: verified ~`4.8e-6` FP32 atomic ULP jitter from `scatter_add` on Apple Silicon MPS.)*
- **320-game holdout (11,074 same-card, same-timestamp plays):**
  - Overall expert placement NLL: `4.044 -> 3.295` (`-0.749 nats`, `KL = 0.272`)
  - Overall mean Euclidean tile error: `3.360 -> 3.343` tiles (`<=1` tile hit `46.6% -> 47.1%`, `<=2` tile hit `59.0% -> 59.4%`)
  - Cannon lane-specific defense (`n=276`): `<=2` tile hit `64.1% -> 65.6%`, NLL `4.014 -> 3.026`
  - Expert-in-pocket plays (`n=146`): mean tile error `3.973 -> 3.922`, NLL `3.875 -> 3.265`

### 3. Telemetry, Replay Auditing & Next Diagnostics

- **Behavioral regression gates:** Automated per-side tracking for opening delay, full-elixir (`>=9.95`) `>=2s` stall durations, engine-verified hero ability cast rates over merged contiguous legal opportunity windows, and zone-level troop deployment audits with 12-second tower-HP loss attribution.
- **Two-slot active ability reconciliation:** Reconciled active-ability deck rosters against game tables (separating active-cost hero/champion abilities from 0-cost passive effects) and audited 20 Hz command dispatch vs 4 Hz legal window boundaries (`mid-window open`, `cross-window execution`, `in-flight-at-end`).
- **Next offline experiment (Cycle Lookahead Counterfactual):** Offline log review revealed an inference cadence floor (~814 ms median interval vs 250 ms sim tick) and an unfilled `next_card = -1` observation slot. Next up is a controlled 3-way offline counterfactual benchmark (A: next card is a needed defensive counter, B: low-utility next card, C: masked `-1`) to separate observation gaps from genuine cycle-planning limitations before running further policy training.

## Repository Contents

| Path | Description |
|---|---|
| `README.md` | Project overview, methodology, and verified offline benchmark highlights |
| `docs/architecture_and_methodology.md` | Sanitized pipeline architecture, PPO stabilization design, frozen-head BC protocol, and evaluation gates |
| `docs/experiments_summary.md` | Structured results from small-batch PPO diagnostics, large-batch PPO `dev128`, frozen-head placement BC, and R8 shaping ablation |
| `docs/r8_ablation_and_diagnostics_log.md` | Round 8 multi-million-step PPO stability diagnostics, decision-frame gating, and PBRS vs pure terminal reward ablation log |
| `LICENSE` | MIT License |

## License

MIT — see [LICENSE](LICENSE).
