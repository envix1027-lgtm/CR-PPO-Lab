# Architecture & Offline RL Methodology

This document summarizes the sanitized engineering design behind **CR-PPO-Lab** for personal offline RL research on a local 1v1 real-time spatial card-strategy simulator.

## 1. Environment & Observation Interface

- **Simulation cadence:** Underlying deterministic physics run at 20 Hz (`50 ms` ticks); RL decisions execute at 4 Hz (`250 ms`, 5 ticks per decision step).
- **Action space:** Factorized discrete policy:
  - **Card / Wait / Ability head (7-way):** `0 = WAIT`, `1..4 = hand slots`, `5..6 = active ability slots 0 & 1`.
  - **Conditional spatial placement head (576-way):** `32 x 18` seat-normalized tile grid (`cell = 18 * y + x`), strictly masked to engine-verified legal deploy tiles for the chosen card.
- **Recurrent state:** Continuous LSTM rollout from `tick = 0` without mid-episode state resets, preventing train/eval recurrent state distribution shift.

## 2. Stabilizing Recurrent PPO Fine-Tuning

When fine-tuning a strong pretrained recurrent checkpoint (~724M steps baseline), naive 16-game PPO updates suffered severe policy regression despite near-zero Step-0 log-prob mismatch.

Key stabilizing mechanisms implemented:
1. **Multi-round large-batch accumulation:** Collects rollout rounds until `valid_learner_steps >= 48,384` (~80 games per update across 16 parallel environments) before running 2 PPO epochs over 32-step BPTT chunks.
2. **Batch-1 Pre-Update Verification Gate:** Before applying update 1, asserts:
   - Model weights hash did not mutate during rollout collection.
   - Zero chunk-padding steps enter the policy loss mask (`padding_steps_included_in_pol_mask == 0`).
   - Recalculated log-probabilities on the exact rollout trajectories satisfy `max |Δlogp| < 1e-4` (measured: `1.24e-5` across `58,318` steps).
3. **Conservative update schedule:** Linear warmup over 3 updates (`2e-6 -> 4e-6 -> 6e-6`) followed by constant `6e-6`, explicit KL anchoring (`kl_coef = 0.03`) to the frozen baseline, and symmetric stochastic rollout decoding.

## 3. Frozen-Backbone Conditional Placement Head BC

To test whether spatial micro-placement can be sharpened with zero risk of disturbing card-selection or wait timing:
- **Parameter allowlist:** Only the 4 tensors of `place_conv` (`110,721` parameters) are unlocked; all other **281/285** persistent tensors (encoders, entity attention, LSTM, all 27 BatchNorm layers' stats, `noop_bias`, card-scoring head, value heads) remain strictly frozen in `eval()` FP32 mode.
- **Bit-exact SHA-256 verification:** Raw C-contiguous little-endian CPU tensor bytes are hashed before training and again after reloading the saved checkpoint from disk with `strict=True` (requiring `281/281` exact matches and `>=1` changed trainable tensor).
- **Stratified game-ID-isolated sampling:** Train (640 battles) and holdout (320 battles) splits share zero battle IDs, stratified across high-leverage tactical scenarios (anchor deck, heavy push defense, defensive building lane splits, broken-tower pocket opportunities, and general high-rank winners).
- **Pre-head feature caching:** Frozen encoder + LSTM + FiLM + residual features are computed once from `tick = 0` and stored in FP32 chunked memmaps; legal-tile logits are replayed and verified (`max_abs_diff <= 1e-5`) prior to step 1.
- **Objective:** Equal-weight per play, strictly over legal tiles:
  $$\mathcal{L} = \mathrm{CE}(G_{\sigma=0.7}, r) + 1.0 \cdot \mathrm{KL}(r \parallel r_{\text{ref}})$$
  where $G_{0.7}(c) \propto \exp(-d(c, c^*)^2 / (2 \cdot 0.7^2))$ smooths single-tile human placement variance while the reverse KL preserves the baseline spatial prior.

## 4. Pre-Registered Paired Evaluation & Telemetry

All checkpoints are judged against pre-registered thresholds with **zero automatic promotion**:
- **Paired swap-seat & swap-deck structure:** Every seed is evaluated across mirrored seats and swapped decks (e.g., `dev64` = 48 cross-deck + 16 mirror; `dev128` = two independent 64-game seed sets), using swap-group cluster bootstrap (5,000 replicates) for 95% confidence intervals.
- **Sidecar behavioral telemetry (collected strictly before first match end):**
  - Pacing: first play latency, plays/min, full-elixir (`>=9.95`) stall episodes `>=2s` and `>=10s`.
  - Active abilities: engine-verified `OK` casts over merged contiguous legal opportunity windows per `(battle, seat, slot, unit_uid)`, separating cooldown/elixir-closed frames from genuine opportunity denominators.
  - Tactical zone checks: empty-board bare-bridge troop plays with 12-second own-tower HP loss attribution and defensive vs offensive support breakdowns.
- **Offline latency & observability diagnostics:** Separates model weights from execution loop cadence (e.g., ~814 ms inference interval vs 250 ms simulation ticks) and observation completeness (e.g., missing `next_card` lookahead slot) via deterministic replay and controlled counterfactual tests.
