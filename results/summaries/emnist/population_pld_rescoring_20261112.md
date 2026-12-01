# Population calibration re-scored with PLD (12 Nov 2026)

Purpose: answer the mock review of 12 Nov 2026 (point S5), which said the
"32-44% of clients over the cap" figure for population calibration is scored
with the fixed-order RDP accountant and would be smaller under PLD.

Source runs (server, EMNIST, n = 1000, K = 200, T = 100, q = 0.5, seeds 14-18):
- severe: `<repo>/results/ablations-20261112/eps10__population__seed*.json`
- moderate, equal: `<repo>/results/reference-baselines-20261027/runs/{moderate,equal}__unenforced_mean__seed*.json`

Only `per_client_charges` is used, so no retraining was needed. The schedule of
the population arm does not depend on the accountant.

Scoring: effective multiplier 1.42453 (= fixed_sigma_over_C 1.43376 divided by
rounding_sensitivity_over_C 1.00648), delta = 7.9e-6, cap 10.
- RDP at order 3 with the improved conversion: a client is over the cap from 21 charges.
- PLD (`dp_accounting`, grid 1e-4, pessimistic): a client is over the cap from 24 charges
  (23 charges give 9.86, 24 give 10.09).
- Best integer order in [2, 64]: same threshold as order 3 (21 charges); 100 charges give 25.14.

| Disparity | Over cap, RDP order 3 | Over cap, PLD | Max count | Max eps, RDP | Max eps, PLD |
|---|---|---|---|---|---|
| Severe   | 32.4% (31.5-33.3) | 28.6% (26.8-30.1) | 100 | 30.32 | 23.34 |
| Moderate | 38.6% (37.5-39.3) | 31.2% (29.9-32.2) | 86  | 26.77 | 21.25 |
| Equal    | 43.7% (42.7-44.5) | 18.5% (17.8-19.1) | 36  | 14.06 | 12.66 |

Means over five seeds, range in parentheses.

If the baseline were calibrated with PLD for 20 charges, its effective
multiplier would be 1.336 (eps(20) = 10.00, eps(21) = 10.27, eps(100) = 25.68),
and every client above 20 charges would again be over the cap.
