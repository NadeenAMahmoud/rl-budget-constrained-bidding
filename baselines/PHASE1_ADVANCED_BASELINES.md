# Advanced Baselines — Phase 1 Implementation Notes

**Status:** Environment-agnostic prototypes only. These are not yet integrated with AuctionNet and must not be reported as experimental results.

## LP pacing prototype

The intended offline reference problem is:

\[
\max_{x_j\in[0,1]}\sum_j v_jx_j\quad\text{s.t.}\quad\sum_jp_jx_j\le B,
\]

where `v_j` is the opportunity value and `p_j` is the payment/price under the agreed auction semantics. The Lagrangian selects opportunities for which `v_j - lambda * p_j > 0`. The prototype `LPDualPacing.fit(values, prices, budget)` finds a shadow-price threshold on supplied arrays and exposes `alpha = 1/lambda` as a multiplier.

**Important limitations:** This is a fractional/threshold calibration over supplied opportunities. It is not a proof of optimality for the actual AuctionNet bidding mechanism, and the mapping from `alpha` to environment bid action must be confirmed against Khaled's implementation. Fit it using training-period information only. Never pass validation/test clearing prices into `fit`.

## Contextual bandit prototype

`LinUCBContextualBandit` implements disjoint LinUCB for a finite action grid. `select(context)` chooses an action index; after the immediate reward is observed, `update(context, action_index, reward)` updates that action's linear model. It does not bootstrap future-state value and therefore is a one-step contextual-bandit baseline.

Before integration, the team must agree on:
- context features and normalization (prefer the shared observation, with no leakage);
- action grid and exact mapping to bid coefficient/action;
- immediate reward (must be consistent with the approved comparison objective);
- whether learning occurs during evaluation or only in a designated online adaptation phase;
- reset/persistence behavior between campaigns and seeds.

## Integration gate

Wait for `environment/auction_env.py`, its tests, `experiments/config.json`, and the confirmed `step/reset` contract. Then add an adapter in `baselines/advanced_baselines.py`, run the same validation episodes and trial budget as other non-RL baselines, save selection metadata, and evaluate on test only after freezing choices.
