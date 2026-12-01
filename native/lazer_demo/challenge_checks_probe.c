/* Run exact patched GMP code. The portable sampler adapter is NOT LaZer. */
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <gmp.h>

#ifdef PACE_PORTABLE_ADAPTER
typedef struct { unsigned int d; } test_ring;
typedef struct { test_ring *ring; int64_t coefficients[256]; } test_poly;
typedef test_poly poly_t[1];
typedef struct { test_ring *ring; int64_t omega; unsigned int log2omega; uint64_t eta; } test_params;
typedef test_params abdlop_params_t[1];
typedef struct { uint8_t bytes[128]; size_t length; } test_shake;
typedef test_shake shake128_state_t[1];
static unsigned int fixture_calls;
static uint8_t fixture_first_seed[32];
static int fixture_seed_distinct;
static unsigned int polyring_get_deg (test_ring *ring) { return ring->d; }
/* Deliberately labelled, noncryptographic adapter. It only exercises the exact
 * sampling control flow, including advancing its attempt-bound child seed. */
static void shake128_init (shake128_state_t state) { memset (state, 0, sizeof (*state)); }
static void shake128_absorb (shake128_state_t state, const uint8_t *in, size_t n) {
  if (state->length + n > sizeof (state->bytes)) abort ();
  memcpy (state->bytes + state->length, in, n); state->length += n;
}
static void shake128_squeeze (shake128_state_t state, uint8_t *out, size_t n) {
  size_t i; uint64_t value = UINT64_C (14695981039346656037);
  for (i = 0; i < state->length; i++) value = (value ^ state->bytes[i]) * UINT64_C (1099511628211);
  for (i = 0; i < n; i++) { value ^= value >> 12; value ^= value << 25; out[i] = (uint8_t)value; }
}
static void shake128_clear (shake128_state_t state) { memset (state, 0, sizeof (*state)); }
static void poly_urandom_autostable (poly_t c, int64_t omega, unsigned int bits,
                                    const uint8_t seed[32], uint32_t domain) {
  unsigned int i, d = c->ring->d; (void)bits;
  if (domain != 0) abort ();
  if (!fixture_calls) memcpy (fixture_first_seed, seed, 32);
  else fixture_seed_distinct |= memcmp (fixture_first_seed, seed, 32) != 0;
  memset (c->coefficients, 0, sizeof (c->coefficients));
  if (fixture_calls++ < 2) {
    for (i = 0; i < d / 2; i++) c->coefficients[i] = omega;
    for (i = 1; i < d / 2; i++) c->coefficients[d-i] = -omega;
  } else c->coefficients[0] = 1;
}
static void poly_get_coeffvec_i64 (int64_t *out, poly_t c) {
  memcpy (out, c->coefficients, c->ring->d * sizeof (*out));
}
#else
#include "lazer.h"
#include "python/demo/demo_params.h"
static int controlled_candidates;
static unsigned int controlled_calls;
static uint8_t controlled_first_seed[32];
static int controlled_seed_distinct;
static void _pace_probe_candidate (poly_t c, int64_t omega, unsigned int bits,
                                    const uint8_t seed[32], uint32_t domain) {
  unsigned int i, d = polyring_get_deg (poly_get_ring (c));
  int64_t coefficients[256] = {0};
  if (!controlled_candidates) {
    poly_urandom_autostable (c, omega, bits, seed, domain);
    return;
  }
  if (domain != 0) abort ();
  if (!controlled_calls) memcpy (controlled_first_seed, seed, 32);
  else controlled_seed_distinct |= memcmp (controlled_first_seed, seed, 32) != 0;
  if (controlled_calls++ < 2) {
    for (i = 0; i < d / 2; i++) coefficients[i] = omega;
    for (i = 1; i < d / 2; i++) coefficients[d-i] = -omega;
  } else coefficients[0] = 1;
  poly_set_coeffvec_i64 (c, coefficients);
}
/* Controlled candidates exercise the actual helper's retry path. Ordinary
 * native samples below delegate to the genuine LaZer candidate generator. */
#define poly_urandom_autostable _pace_probe_candidate
#endif

#include "pace_challenge_helpers.h"

int main (void) {
  unsigned int count, index, d, i;
  uint64_t eta;
  int64_t coefficients[256];
  if (scanf ("%u", &count) != 1 || count > 4096) return 2;
  printf ("{\"decisions\":[");
  for (index = 0; index < count; index++) {
    if (scanf ("%u %" SCNu64, &d, &eta) != 2 || d > 256) return 2;
    for (i = 0; i < d; i++) if (scanf ("%" SCNd64, &coefficients[i]) != 1) return 2;
    printf ("%s%s", index ? "," : "", _pace_challenge_norm_within_bound (coefficients, d, eta) ? "true" : "false");
  }
#ifdef PACE_PORTABLE_ADAPTER
  {
    test_ring ring = {.d = 64};
    poly_t c = {{.ring = &ring}};
    abdlop_params_t params = {{.ring = &ring, .omega = 8, .log2omega = 5, .eta = 140}};
    const uint8_t seed[32] = {19};
    uint32_t attempts = _pace_lnp_sample_challenge (c, seed, params);
    int good = attempts == 2 && fixture_calls == 3 && fixture_seed_distinct && c->coefficients[0] == 1;
    printf ("],\"retries_checked\":%s,\"native_sampler_checked\":false,\"native_samples\":[]}\n", good ? "true" : "false");
    return good ? 0 : 3;
  }
#else
  {
    unsigned int shape, trial; int first = 1, retry_good;
    lazer_init ();
    {
      POLYRING_T (ring, param->tbox_params->tbox->ring->q, 64);
      abdlop_params_t params = {{.ring = ring, .omega = 8, .log2omega = 5, .eta = 140}};
      poly_t c; const uint8_t seed[32] = {19}; uint32_t attempts;
      poly_alloc (c, ring); controlled_candidates = 1;
      attempts = _pace_lnp_sample_challenge (c, seed, params);
      poly_get_coeffvec_i64 (coefficients, c);
      retry_good = attempts == 2 && controlled_calls == 3 && controlled_seed_distinct && coefficients[0] == 1;
      controlled_candidates = 0; poly_free (c);
    }
    printf ("],\"retries_checked\":%s,\"native_sampler_checked\":true,\"native_samples\":[", retry_good ? "true" : "false");
    if (!retry_good) return 3;
    for (shape = 0; shape < 2; shape++) {
      POLYRING_T (ring, param->tbox_params->tbox->ring->q, shape ? 128 : 64);
      abdlop_params_t params = {{.ring = ring, .omega = shape ? 2 : 8,
                                .log2omega = shape ? 3 : 5, .eta = shape ? 59 : 140}};
      poly_t c, again;
      poly_alloc (c, ring); poly_alloc (again, ring);
      for (trial = 0; trial < 8; trial++) {
        uint8_t seed[32] = {0}; uint32_t attempts, repeated;
        int64_t other[256]; int reproducible;
        seed[0] = (uint8_t)trial; seed[1] = (uint8_t)shape;
        attempts = _pace_lnp_sample_challenge (c, seed, params);
        repeated = _pace_lnp_sample_challenge (again, seed, params);
        poly_get_coeffvec_i64 (coefficients, c); poly_get_coeffvec_i64 (other, again);
        reproducible = attempts == repeated && !memcmp (coefficients, other, polyring_get_deg (ring) * sizeof (int64_t));
        printf ("%s{\"omega\":%" PRId64 ",\"eta\":%" PRIu64 ",\"retries\":%u,\"reproducible\":%s,\"coefficients\":[",
                first ? "" : ",", params->omega, params->eta, attempts, reproducible ? "true" : "false");
        first = 0;
        for (i = 0; i < polyring_get_deg (ring); i++) printf ("%s%" PRId64, i ? "," : "", coefficients[i]);
        printf ("]}");
        if (!reproducible) return 4;
      }
      poly_free (c); poly_free (again);
    }
    printf ("]}\n");
  }
  return 0;
#endif
}
