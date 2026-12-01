//! Public ledger policy. A member computes it from committed state alone.

use crate::accountant::AccountantConfig;
use crate::crypto::Transcript;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LedgerRecalibration {
    pub horizon: u64,
    pub warmup_releases: u64,
    pub max_sigma_milli: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct PolicyState {
    floor: u64,
    // Client id -> (number of charges, last charged release, numbered from one).
    participation: BTreeMap<u64, (u64, u64)>,
}

impl PolicyState {
    pub(crate) fn new(floor: u64) -> Self {
        Self { floor, participation: BTreeMap::new() }
    }

    pub(crate) fn next_count(&self, client: u64) -> u64 {
        self.participation.get(&client).map_or(1, |&(count, _)| count + 1)
    }

    pub(crate) fn commit(&mut self, floor: u64, round: u64, clients: &[u64]) {
        self.floor = floor;
        for &client in clients {
            self.participation.insert(client, (self.next_count(client), round));
        }
    }

    pub(crate) fn bind(&self, t: &mut Transcript) {
        t.bytes(b"ledger-recalibration").u64(self.floor).u64(self.participation.len() as u64);
        for (&client, &(count, last)) in &self.participation {
            t.u64(client).u64(count).u64(last);
        }
    }

    pub(crate) fn floor(
        &self, policy: LedgerRecalibration, acc: &AccountantConfig, round: u64,
        min_sigma: u64, k: usize, clients: impl ExactSizeIterator<Item = u64>,
        ledgers: &BTreeMap<u64, u64>,
    ) -> u64 {
        let left = policy.horizon.saturating_sub(round);
        if round < policy.warmup_releases || left == 0 {
            return self.floor.max(min_sigma);
        }
        // Public activity forecast: (charges + 5K/n)/(round + 5).
        // Compare the gap to max(warmup, 1/forecast) with integer arithmetic.
        let n = clients.len() as u128;
        let k = k as u128;
        let budget = acc.budget();
        let remaining: Vec<_> = clients.filter_map(|client| {
            let (count, last) = self.participation.get(&client).copied().unwrap_or((0, 0));
            let gap = round - last;
            let active = gap <= policy.warmup_releases
                || gap as u128 * (count as u128 * n + 5 * k) <= (round as u128 + 5) * n;
            active.then(|| budget.saturating_sub(ledgers.get(&client).copied().unwrap_or(0)))
        }).collect();
        let need = (11 * k * left as u128).div_ceil(10);
        let fits = |sigma| {
            let charge = acc.charge(sigma);
            remaining.iter().map(|&r| {
                r.checked_div(charge).unwrap_or(left).min(left) as u128
            }).sum::<u128>() >= need
        };
        // One downward recalibration at the end of warmup; afterwards only raise.
        let mut lo = if round == policy.warmup_releases { min_sigma } else { self.floor.max(min_sigma) };
        let mut hi = acc.sigma_milli_max;
        if lo >= hi || !fits(hi) { return hi; }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if fits(mid) { hi = mid; } else { lo = mid + 1; }
        }
        lo
    }
}
