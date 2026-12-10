# Experiment Results Summary

All numbers below come from deterministic offline runs on local Apple Silicon (MPS + CPU simulator), evaluated strictly under pre-registered criteria without checkpoint cherry-picking.

## 1. Recurrent PPO Stability: Small-Batch vs Large-Batch

| Experiment | Rollout / Update | Key Setup | Paired Eval vs Baseline | Net Tower HP% | Outcome |
|---|---:|---|---|---:|---|
| Small-batch diagnostic (Path 2E) | 16 games / update | `u008`, symmetric stochastic, KL anchor | `25W–0D–39L` (`39.06%`) | `-6.24%` | Confirmed small-batch gradient noise degrades policy despite `max \|Δlogp\| = 2e-6` parity |
| Large-batch PPO (Path 3A, Set A) | 80 games (`>=48k` steps) / update | `u008` (640 games total), BPTT-32, LR warmup `2e-6->6e-6`, Batch-1 gate PASS (`1.24e-5`) | `38W–0D–26L` (`59.38%`, CI95 `[43.8%, 73.4%]`) | `+4.37%` | `4/4` behavior gates passed |
| Large-batch PPO (Path 3A, Set B) | Same checkpoint (`u008`) | Independent 64-game paired seed set | `30W–0D–34L` (`46.88%`, CI95 `[32.8%, 60.9%]`) | `-1.59%` | `3/4` behavior gates passed |
| **Large-batch PPO Combined (128g)** | Same checkpoint (`u008`) | 64 paired swap-groups (128 games, `0` anomalies) | **`68W–0D–60L` (`53.12%`, CI95 `[42.97%, 63.28%]`)** | **`+1.39%`** | **Collapse eliminated; no promotion (`CI95_lo <= 50%`)** |

## 2. Frozen-Backbone Conditional Placement Head BC (`place_conv` Only)

- **Trainable tensors:** `4 / 285` (`place_conv.{0,2}.{weight,bias}`, `110,721` params).
- **Frozen integrity:** `281 / 281` persistent tensors verified bit-exact SHA-256 after `strict=True` reload; `0 / 292,630` held-out 4 Hz live frames changed top-1 card/wait/ability selection.
- **Training curve (160 AdamW steps, 10,240 plays):** Total loss `5.2604 -> 3.8331` (`CE: 5.2604 -> 3.5854`, `KL: 0.0000 -> 0.2476`).

### 320-Game Held-Out Same-Card Same-Timestamp Placement Breakdown (`11,074` plays)

| Category | Plays (Games) | Mean Tile Dist (`Base -> Cand`, `Δ`) | `<=1` Tile Hit | `<=2` Tile Hit | Expert NLL (`Base -> Cand`) | `KL(Cand \|\| Base)` |
|---|---:|---:|---:|---:|---:|---:|
| **All qualifying plays** | 11,074 (320) | `3.360 -> 3.343` (`-0.017`) | `46.6% -> 47.1%` | `59.0% -> 59.4%` | `4.044 -> 3.295` | `0.272` |
| Low-cost defense (`<=2` cost vs own-half threat) | 1,612 (212) | `3.464 -> 3.460` (`-0.005`) | `39.5% -> 39.4%` | `54.0% -> 53.8%` | `4.401 -> 3.689` | `0.256` |
| Defensive building lane split (single-lane threat) | 276 (120) | `1.981 -> 1.968` (`-0.014`) | `48.9% -> 50.4%` | `64.1% -> 65.6%` | `4.014 -> 3.026` | `0.267` |
| — Left-lane threat | 138 (80) | `1.661 -> 1.640` (`-0.021`) | `54.3% -> 55.1%` | `69.6% -> 70.3%` | `3.750 -> 2.860` | `0.267` |
| — Right-lane threat | 138 (83) | `2.302 -> 2.296` (`-0.006`) | `43.5% -> 45.7%` | `58.7% -> 60.9%` | `4.278 -> 3.193` | `0.268` |
| Heavy ranged push defense | 1,239 (90) | `3.247 -> 3.226` (`-0.020`) | `48.0% -> 48.7%` | `61.3% -> 61.3%` | `3.987 -> 3.191` | `0.265` |
| Broken-tower pocket (all opportunities) | 1,088 (119) | `3.935 -> 3.950` (`+0.015`) | `37.3% -> 37.9%` | `50.4% -> 50.5%` | `4.284 -> 3.557` | `0.282` |
| — Expert actually played in pocket | 146 (67) | `3.973 -> 3.922` (`-0.051`) | `43.8% -> 43.8%` | `58.9% -> 57.5%` | `3.875 -> 3.265` | `0.273` |

**Takeaway:** Updating only `place_conv` cleanly sharpened probability calibration (`-0.75 nats` NLL) with zero card-selection drift, while greedy argmax tile error shifted modestly (`-0.017` tiles overall, `-0.051` on pocket plays), indicating that larger spatial micro improvements likely require unlocking upstream spatial conditioning (`place_res` / `film_full`) or combining with RL fine-tuning.

## 3. Round 8 Recurrent PPO: Reward Shaping vs Pure Terminal Reward Ablation

In multi-million-step recurrent PPO fine-tuning (`128` parallel envs, `~106k` steps/update), we eliminated two distinct collapse modes—bidirectional KL LR runaway (diluted by `~78%` `WAIT` frames) and PBRS shaping interference under finite-horizon GAE:

- **Decision-frame gating (`p(wait) < 0.98`):** Isolated the `22.64%` of live frames covering `97.3%` (`512/526`) of actual card plays for KL, clip, and per-head entropy monitoring.
- **PBRS vs Pure Terminal (`E1` vs `E2`):** With PBRS enabled (`E1`), cumulative shaping correlated negatively with episode outcome (`corr ≈ -0.68`) and drove monotonically rising decision-frame entropy. Disabling shaping (`E2`, pure `±1` terminal reward) immediately stabilized entropy (`card: 0.376 -> 0.380`, `place: 1.791 -> 1.775`), aligned advantage signs (`adv_tail_win > 0`, `adv_tail_loss < 0`), and achieved **`57.03%` (`73W–0D–55L`)** across `4/4` paired suites at `1M` steps.
- **Continuation (`E2b`, `1.08M -> 1.50M`):** Sustained `ev = 0.949–0.956`, flat entropy, and positive-win / negative-loss tail advantages across `u=011..014` before hitting a resume-time snapshot cache bug at `u=015`.

See [docs/r8_ablation_and_diagnostics_log.md](r8_ablation_and_diagnostics_log.md) for the full elimination matrix and per-update telemetry.
