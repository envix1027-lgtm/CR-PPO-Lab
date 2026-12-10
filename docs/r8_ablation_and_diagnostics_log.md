# Round 8 Recurrent PPO: Stability Diagnostics & Reward Shaping Ablation Log

This log documents a controlled sequence of offline diagnostic experiments investigating policy degradation during large-scale recurrent PPO fine-tuning (`35M`-parameter Spatial CNN + Entity Attention + LSTM actor-critic, `128` parallel simulation environments, `~106k` learner steps/update).

> **Sanitization note:** All environment details, hardware identifiers, checkpoint paths, and internal asset names are omitted. Only reproducible RL methodology, diagnostic telemetry, and ablation outcomes are recorded.

---

## 1. Initial Symptom & Root-Cause Elimination Matrix

Starting from a strong pretrained actor-critic baseline (`Baseline-R7`), early multi-million-step PPO runs showed healthy performance at `1M` steps (`55%–61%` paired gate win rate vs `Baseline-R7`) followed by monotonic win-rate collapse between `2M` and `3M` steps.

We isolated candidate failure modes one by one using fixed-seed 128-game paired evaluation gates (`4` deck suites × `32` paired games) and per-update rollout health telemetry:

| Run | Key Intervention | Gate @ 1M | Gate @ 2M | Gate @ 3M | Decision-Frame Entropy Trend | Verdict |
|---|---|---:|---:|---:|---|---|
| `Run-1` | Bidirectional KL LR controller (`up to 2e-5`), PBRS shaping ON | `54.7%` | Collapsed | — | Collapsed (`0.104 -> 0.02`) | **Eliminated LR runaway:** All-frame KL was diluted by `~78%` deterministic `WAIT` frames, causing the controller to escalate LR into a collapse feedback loop. |
| `Val-1` | Fixed `lr=5e-6`, down-only LR controller, decision-frame (`p(wait) < 0.98`) KL/entropy gating, PBRS shaping ON | `55.5%` | `40.6%` | `21.1%` (tripped) | Monotonically **rising** | **Ruled out LR blowup:** Policy still degraded with flat `lr=5e-6` and small KL; discovered `77.8%` effective mirror self-play due to empty PFSP pool fallback. |
| `Val-2` | Fixed opponent mix (`50%` anchors / `30%` self-play / `20%` snapshots), PBRS shaping ON | `60.9%` | `34.4%` (tripped) | — | Monotonically **rising** | **Ruled out opponent mix:** Even with `68.4%` fixed anchors, win rate still collapsed and decision-frame entropy rose monotonically. |
| `E1` | Fixed opponent (`Imitation-Anchor`), `delay=0`, PBRS shaping ON, `[HEALTH]` telemetry | — | — | — | Stopped at `u=003` | **Root cause exposed:** `corr(shaped_sum, outcome) ≈ -0.68`; win-episode decision advantages were *lower* than loss-episode advantages (`adv_dec_win < adv_dec_loss`). |
| **`E2`** | **Same as `E1`, but `--shaping-off` (pure `±1` terminal reward), 10 updates (`1.08M` steps)** | **`57.03%`** (`73W–0D–55L`) | — | — | **Completely flat** (`card: 0.376 -> 0.380`, `place: 1.791 -> 1.775`) | **Breakthrough:** Entropy stabilized immediately; all `4/4` eval suites `>= 50%`; tail/play advantages flipped to correct sign (`win > loss`) by `u=008`. |
| **`E2b`** | **Resume from `E2` (`1.08M -> 3M`), `--shaping-off`, full league (`50%` anchor / `30%` SP / `20%` hist)** | — | Stopped at `u=015` (`1.50M`) by resume-cache bug | — | **Completely flat** (`card: 0.350 -> 0.368`, `place: 1.801 -> 1.794`) | **Confirmed healthy through `1.50M`:** `ev = 0.949–0.956`, `adv_tail_win > 0` & `adv_tail_loss < 0` on all 4 updates (`u=011..014`). |

---

## 2. Key Technical Findings

### 2.1 Decision-Frame Filtering Is Essential for Real-Time `WAIT`-Dominated Policies
In 4 Hz real-time card-strategy play, `~77%–78%` of frames are high-confidence `WAIT` frames (`p(wait) >= 0.98`). Computing KL divergence, clip fraction, or entropy over all frames dilutes policy movement by ~4× and breaks adaptive LR/entropy controllers.

- **Verified threshold (`p(wait) < 0.98` with `>= 2` legal actions):** On 16 full-length diagnostic games (`0` truncated), decision frames accounted for `22.64%` of live frames and covered `512 / 526` (`97.3%`) of actual card plays.
- **Per-head monitoring:** Tracking `wait_act`, `card`, `place`, and `ability` entropies separately on decision frames immediately distinguished entropy collapse (`Run-1`) from policy flattening under conflicting reward signals (`Val-1`, `Val-2`).

### 2.2 Why Potential-Based Reward Shaping (PBRS) Broke Short-Horizon GAE
Although PBRS is theoretically policy-invariant under exact value functions and infinite-horizon returns, finite-horizon GAE (`γ=0.997, λ=0.95`, effective credit window ~25–40 steps) with an imperfect critic makes short-term advantage estimation dominated by the shaping potential `Φ(s)`.

- In `E1`, cumulative shaping rewards correlated negatively with episode outcome (`corr ≈ -0.68`), causing short-horizon advantages to push the policy in a direction conflicting with terminal win/loss.
- The competing gradients between shaping and terminal rewards flattened the policy distribution (manifesting as monotonically rising decision-frame entropy and collapsing win rate).
- Disabling shaping (`--shaping-off` in `E2`) immediately halted entropy drift and restored positive-win / negative-loss advantage alignment as the critic adapted to pure terminal `±1` returns.
- Independent code audits of the rollout action sampler (`sample_policy_actions_active`) and GAE implementation (`gae_complete`) confirmed no log-prob parity or advantage-sign bugs (`mean |ratio - 1| ≈ 0.0012` attributable to AMP rollout vs fused-LSTM learner numerical noise).

### 2.3 Detailed Telemetry: `E2` (`u=001..010`) and `E2b` (`u=011..014`)

Selected per-update `[HEALTH]` and `[S2]` metrics under pure terminal reward (`--shaping-off`, `lr=5.00e-6`):

| Update | Global Steps | Opponent | Train WR | Critic EV | `adv_tail_win` | `adv_tail_loss` | `card` Ent | `place` Ent |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `E2 u=008` | `862k` | `Imitation-Anchor` | `0.344` | `0.92+` | `+0.0624` | `+0.031` | `0.378` | `1.78` |
| `E2 u=010` | `1,077,834` | `Imitation-Anchor` | `0.359` | `0.94+` | `+0.0611` | `+0.0239` | `0.380` | `1.775` |
| `E2b u=011` | `1,183,880` | `self_play` | `0.531` | `0.954` | `+0.0452` | `-0.0196` | `0.350` | `1.801` |
| `E2b u=012` | `1,290,431` | `self_play` | `0.508` | `0.949` | `+0.0693` | `-0.0468` | `0.346` | `1.786` |
| `E2b u=013` | `1,397,578` | `Baseline-R7` | `0.391` | `0.952` | `+0.0377` | `-0.0574` | `0.380` | `1.791` |
| `E2b u=014` | `1,504,271` | `Imitation-Anchor` | `0.391` | `0.956` | `+0.0839` | `-0.0253` | `0.368` | `1.794` |

**`E2` 1M Paired Gate (`128` games vs `Baseline-R7`):** `73W–0D–55L` (`57.03%`), all `4/4` suites `>= 50%` (`16–16`, `18–14`, `20–12`, `19–13`).

---

## 3. Engineering Lesson & Next Steps

### Resume-Time Snapshot Cache Bug (`E2b u=015`)
When resuming `E2b` into a fresh output directory, the checkpoint restored `hist_snaps=1` (`r8_hist_001M`) in the league scheduler, but did not repopulate `opp_state_cache` with historical snapshot weights from the source checkpoint directory. On `u=015` (the first update that sampled `r8_hist_001M`), the learner raised `KeyError: 'r8_hist_001M'`.

**Planned Fixes Before Resuming `1.50M -> 3.00M`:**
1. On `--resume`, scan both the source checkpoint directory and `--output-dir` to reload all referenced historical snapshot weights into `opp_state_cache` (and prune any missing tags from `hist_tags`).
2. Wrap the training entrypoint in `try/finally` so automatic post-run shutdown/cleanup hooks execute reliably even on uncaught exceptions.
3. Resume `E2b` from `1.50M` through the `2M` and `3M` paired gates to confirm sustained `>= 50%` win rate and flat decision-frame entropy before scaling to full Stage A (`50M` steps).
