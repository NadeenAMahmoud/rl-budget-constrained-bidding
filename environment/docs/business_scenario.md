# Business scenario mapping: hypothetical Mazaya Egypt campaign

Owner: Khaled Mohasen.

The scenario is **hypothetical**. AuctionNet data comes from a simulated advertising platform (Alibaba / Alimama); it is not Mazaya Egypt data
and not data from the Egyptian market. Results describe method behavior, not expected performance in Egypt.

## Mapping

| Business element | Hypothetical Mazaya Egypt assumption | AuctionNet quantity (benchmark data) |
|---|---|---|
| Advertiser | Mid-size retail advertiser running a performance campaign | One of the 48 advertisers (`advertiserNumber`) |
| Objective | Maximize purchases (conversions) within the campaign budget at an acceptable cost per purchase | Count of simulated conversions (AuctionNet reward); equal value per conversion is an assumption |
| Campaign duration | One campaign day split into 48 decision steps (assumed 30 minutes each; to be checked against the AuctionNet paper) | One delivery period, `timeStepIndex` 0-47 |
| Campaign budget | Daily budget | `budget` of the advertiser in the period (benchmark units, not EGP) |
| Impression opportunities | Ad requests on the platform | About 500,000 per period (`pvIndex`) |
| Conversion value | One purchase = one unit of value | One conversion = 1; ROAS would need an average order value (not in the data) |
| Target CPA | Maximum acceptable cost per purchase | `CPAConstraint` |
| Spending behavior | Bid on many requests at once, adjust every step | One bid coefficient per step, bid = coefficient x pValue x CPA |
| Budget pacing | Spread spend over the day; never exceed the budget | Hard budget in the environment; PID baseline follows a traffic-proportional spend schedule |

CPA is used rather than ROAS because AuctionNet defines a CPA constraint and an official score built on it; conversion values in currency are not available.

## Budget levels

| Level | Budget | Notes |
|---|---|---|
| Low | 0.5 x reference budget | Tight budget: spend timing matters most |
| Medium | 1.0 x reference budget | Budget in the dataset |
| High | 2.0 x reference budget | May not be fully spendable |

The reference budget is each advertiser's `budget` in the dataset. Scaling changes only our advertiser's budget; competitor bids are replayed.
Section 5 of Khaled's notebook measures the utilization reachable at each level with high bid coefficients. If the high level cannot be spent even at the maximum coefficient,
its results show that extra budget brings no gain in this replay setting; report this rather than changing the level silently.

## Benchmark facts vs assumptions

- Benchmark data: budgets, CPA constraints, opportunities, pValues, logged bids, prices, conversions.
- Assumptions: the advertiser identity, a day of 48 steps, value per conversion, mapping of budget units to money, the budget levels, target utilization and penalty sizes.

## Items for mentor validation (Basem Samy)

1. Mid-size retail advertiser profile and campaign objective (purchases).
2. Target CPA as the efficiency KPI (instead of ROAS) and equal value per conversion.
3. Budget levels 0.5x / 1x / 2x as realistic budget variation.
4. Target utilization (default 0.8) and the penalties for underspend, CPA violation and overspend.
5. Campaign length of one day with 48 adjustments.

No mentor feedback has been recorded yet. Add the mentor's actual comments here after the checkpoint.
