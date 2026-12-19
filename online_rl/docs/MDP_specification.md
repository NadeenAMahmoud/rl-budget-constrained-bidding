# MDP specification: budget-constrained bidding on AuctionNet

Owner: Nadeen Ayman. Implementation: `environment/auction_env.py` (environment, Khaled) and `online_rl/rewards.py` (rewards).

"Online RL" in this project means the agent learns by interacting with a replay simulator built from AuctionNet logs, not in a live advertising market.
The objective counts simulated conversions. Every conversion is assumed to have the same value; the data has no revenue, so no ROAS is computed.

## Episode

One episode is one campaign: one advertiser in one AuctionNet delivery period, with $T = 48$ decision steps.
At step $t$ a batch of $N_t$ impression opportunities arrives (about 10,000; decisions are made per step, not per impression, as in the official AuctionNet agents).
Training episodes come from the training periods; validation and test episodes come from later periods.

Notation: $B$ budget ($B = k \cdot B_{\mathrm{ref}}$, $k \in \{0.5, 1, 2\}$, $B_{\mathrm{ref}}$ the dataset budget), $C$ target CPA (`CPAConstraint`),
$p_i, \sigma_i$ the conversion probability and its uncertainty for opportunity $i$, $\pi_i$ the price to win it, $S_t$ the spend before step $t$.

## Action

$a_t \in [-1, 1]$, mapped to a bid coefficient $\alpha_t = \frac{a_t + 1}{2}\,\alpha_{\max}$ ($\alpha_{\max}$ = `max_bid_coef`).
Every opportunity of the step receives the bid $b_i = \alpha_t \, p_i \, C$, i.e. the coefficient times the estimated value $p_i C$.
This follows the official AuctionNet strategies, which bid $\alpha \cdot p_i$ with $\alpha$ on the scale of the CPA.

## Transition

For the opportunities of step $t$:

1. win: $w_i = \mathbb{1}[b_i \ge \pi_i \wedge b_i > 0]$, where $\pi_i$ is fixed in the logs (competitor bids are replayed, not reactive).
   With `price_source = "official_lwc"`, $\pi_i$ is the logged `leastWinningCost` (official offline evaluation rule). With the default
   `"competitor"`, $\pi_i$ is the 3rd highest bid of the other advertisers; this is a project modification, not the official rule;
2. hard budget: if $\sum_i w_i \pi_i > B - S_t$, won opportunities are removed in random order until the cost fits (official over-cost rule);
3. cost: $c_t = \sum_i w_i \pi_i$, and $S_{t+1} = S_t + c_t$;
4. conversions: $y_i = w_i \, \mathbb{1}[u_i < \mathrm{clip}(p_i + \sigma_i z_i, 0, 1)]$, with $z_i \sim N(0,1)$, $u_i \sim U(0,1)$ (official offline evaluation);
5. the next batch of opportunities is exogenous (taken from the logs) and does not depend on the action.

The action changes the future only through the budget $S_{t+1}$ and the past-step statistics in the state, which is why spending decisions have sequential consequences: money spent now is not available for later, possibly cheaper or more valuable, opportunities.

## State

Observation $o_t$ (11 features, clipped to $[-10, 10]$). Non-budget features are normalized by $B_{\mathrm{ref}}$ (not $B$), so only the budget features carry the budget level.

| Feature | Definition | Available at decision time because |
|---|---|---|
| `time_left` | $(T - t)/T$ | clock |
| `budget_left_ratio`* | $(B - S_t)/B$ | own spend |
| `remaining_budget_ref`* | $(B - S_t)/B_{\mathrm{ref}}$ | own spend |
| `last_spend_ref`* | $c_{t-1}/B_{\mathrm{ref}}$ | own spend |
| `last_value_ref` | $C \sum y_{t-1} / B_{\mathrm{ref}}$ | observed conversions |
| `total_value_ref` | $C \sum_{s<t} y_s / B_{\mathrm{ref}}$ | observed conversions |
| `current_value_ref` | $C \sum_{i \in t} p_i / B_{\mathrm{ref}}$ | pValues of the current step are given to the bidder |
| `current_traffic` | $N_t / \bar N$ ($\bar N$ from training periods) | current step's opportunities |
| `last_price_ratio` | mean logged `leastWinningCost` / mean $p_i C$ of step $t-1$ | official history input `historyLeastWinningCost` |
| `last_win_rate` | wins / $N_{t-1}$ | own auction results |
| `last_action` | $a_{t-1}$ | own action |

\* budget features removed in Ablation B. Prices $\pi_i$ of the current or future steps, future traffic and the random conversion draws are never observed.

**Markov property.** The budget and time dynamics are Markov in $(t, S_t)$, which the state contains. The process is still partially observable:
competition and conversion rates vary over time and are summarized only by the last step, and future traffic is unknown.
We treat the problem as a POMDP approximated by this observation (no recurrent policy).

## Reward (training signal)

All rewards are in conversions, divided by $B_{\mathrm{ref}}/C$ when `normalize` is true.

- Raw: $r_t = \sum_i y_i$.
- Shaped: $r_t = \sum_i y_i$; at the last step additionally $-\lambda_u U - \lambda_c V$ with
  $U = \max(0, \rho - S_T/B)\,B/C$ (underspend below the target utilization $\rho$) and
  $V = \max(0, S_T - C\,Y_T)/C$ ($Y_T$ total conversions; spend not justified at the target CPA). Applied once.
- Soft budget (soft environment only): $r_t = \sum_i y_i - \lambda_o (O_t - O_{t-1})/C$ with $O_t = \max(0, S_t - B)$; the increments sum to the final overspend, so it is penalized once.

## Initial and terminal states

- Initial: $t = 0$, $S_0 = 0$, campaign drawn uniformly from the training episodes (fixed episode index for evaluation).
- Terminal: $t = T$, or remaining spend room below 0.1 (`min_remaining_budget`, official value). Truncation is not used.

## Policy and discount

Stochastic policy $\pi_\theta(a_t \mid o_t)$ (PPO or SAC, selected in the pilot); evaluation uses the deterministic action.
Discount: $\gamma = 1$ by default. The research objective is the undiscounted total of conversions over a finite 48-step campaign, and
`time_left` is part of the state, so an undiscounted objective is well defined. With $\gamma < 1$ (0.99 is a tuning candidate) later
conversions and the end-of-episode penalties are down-weighted (0.99^47 is about 0.62), which favors early spending; the tuning
candidate is kept only to check training stability, and selection uses undiscounted validation metrics.

Reward normalization: dividing by $B_{\mathrm{ref}}/C$ is a constant per campaign, so it does not change the best actions within one
campaign, but it weights campaigns by their size when one policy is trained on all of them (each campaign counts its conversions relative
to what its budget buys at the target CPA). Evaluation always reports unnormalized conversion counts.

## Optimization objective and constraint

$$\max_\pi \; \mathbb{E}\Big[\sum_{t=0}^{T-1} \sum_i y_{i,t}\Big] \quad \text{subject to} \quad \sum_{t=0}^{T-1} c_t \le B \text{ in every episode.}$$

## Separation of concepts

| Concept | Where |
|---|---|
| Training reward | raw / shaped / soft functions above |
| Environment constraint | hard budget enforced by the environment (zero violations by design); soft variant allows up to `soft_spend_cap` x B |
| Evaluation metrics | conversion count (primary), spend, utilization, CPA, CPA violations, hard-budget violations, overspend (soft only), AuctionNet score $Y \cdot \min(1, (C/\mathrm{CPA})^2)$ |
| Business objective | most conversions for the campaign budget at an acceptable CPA (see `business_scenario.md`) |

## Limitations

- Replay: competitors do not react to our bids; prices come from the logged bids. Slot exposure is ignored, as in the official offline evaluation.
- One coefficient per step for all opportunities in the step.
- Conversions are sampled from the dataset's pValue (the logs cannot show conversions of impressions that were not won).

## Assumptions for mentor validation

Target utilization $\rho$, penalty coefficients, equal value per conversion, CPA as the target metric (instead of ROAS),
$\gamma = 1$, reward normalization by $B_{\mathrm{ref}}/C$, and the competitor-price replay variant. No mentor approval is recorded.
