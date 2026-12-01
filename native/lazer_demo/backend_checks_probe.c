/* Exact patched helper bodies, with either LaZer or an explicit test adapter.
 * The portable integer adapter is NOT a proof engine or native LaZer result. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>

#ifdef PACE_PORTABLE_ADAPTER
typedef struct { unsigned int nlimbs; uint64_t limbs[2]; int neg; } test_int;
typedef test_int int_t[1];
typedef test_int *int_ptr;
typedef const test_int *int_srcptr;
typedef struct { test_int q[1]; unsigned int degree; } test_ring;
typedef test_ring *polyring_srcptr;
typedef struct { test_ring *ring; test_int coefficients[64]; } test_poly;
typedef test_poly *poly_ptr;
typedef struct { test_ring *ring; unsigned int count; test_poly *elements; } test_vec;
typedef test_vec polyvec_t[1];
typedef test_vec *polyvec_ptr;
#define INT_T(name, count) int_t name = {{.nlimbs = (count)}}
static __uint128_t value (int_srcptr a) {
  return ((__uint128_t)a->limbs[1] << 64) | a->limbs[0];
}
static void assign (int_ptr r, __uint128_t a, int neg) {
  r->limbs[0] = (uint64_t)a; r->limbs[1] = (uint64_t)(a >> 64); r->neg = neg;
}
static void int_set (int_ptr r, int_srcptr a) { assign (r, value (a), a->neg); }
static void int_set_i64 (int_ptr r, int64_t a) {
  assign (r, a < 0 ? (uint64_t)0 - (uint64_t)a : (uint64_t)a, a < 0);
}
static void int_mul (int_ptr r, int_srcptr a, int_srcptr b) {
  assign (r, value (a) * value (b), a->neg != b->neg);
}
static int int_gt (int_srcptr a, int_srcptr b) { return value (a) > value (b); }
static void int_sub (int_ptr r, int_srcptr a, int_srcptr b) {
  if (value (a) < value (b)) abort ();
  assign (r, value (a) - value (b), 0);
}
static test_ring *polyvec_get_ring (polyvec_ptr v) { return v->ring; }
static int_ptr polyring_get_mod (test_ring *r) { return r->q; }
static unsigned int polyring_get_deg (test_ring *r) { return r->degree; }
static test_ring *poly_get_ring (poly_ptr p) { return p->ring; }
static unsigned int polyvec_get_nelems (polyvec_ptr v) { return v->count; }
static poly_ptr polyvec_get_elem (polyvec_ptr v, unsigned int i) { return &v->elements[i]; }
static int_ptr poly_get_coeff (poly_ptr p, unsigned int k) { return &p->coefficients[k]; }
static void poly_fromcrt (poly_ptr p) { (void)p; }
static void polyvec_alloc (polyvec_ptr v, test_ring *r, unsigned int count) {
  unsigned int i, k;
  v->ring = r; v->count = count; v->elements = calloc (count, sizeof (test_poly));
  if (!v->elements) abort ();
  for (i = 0; i < count; i++) {
    v->elements[i].ring = r;
    for (k = 0; k < r->degree; k++) v->elements[i].coefficients[k].nlimbs = 1;
  }
}
static void polyvec_set_zero (polyvec_ptr v) {
  unsigned int i, k;
  for (i = 0; i < v->count; i++)
    for (k = 0; k < v->ring->degree; k++) int_set_i64 (&v->elements[i].coefficients[k], 0);
}
static void polyvec_free (polyvec_ptr v) { free (v->elements); }
#else
#include "lazer.h"
#include "python/demo/demo_params.h"
#endif

#include "pace_backend_helpers.h"

static void set_first (polyvec_t vector, int64_t first) {
  polyvec_set_zero (vector);
  int_set_i64 (poly_get_coeff (polyvec_get_elem (vector, 0), 0), first);
}

int main (int argc, char **argv) {
  unsigned int i, group, repetition, checks = 0;
  int a, b, allowance, accepted;
  polyvec_t z21, residual;
  INT_T (bound, 2);
  const struct rlimit no_core = {0, 0};
  if (setrlimit (RLIMIT_CORE, &no_core)) return 2;
#ifdef PACE_PORTABLE_ADAPTER
  test_ring fixture = {.q = {{.nlimbs = 1, .limbs = {9007199254740997ULL, 0}}}, .degree = 64};
  polyring_srcptr ring = &fixture;
#else
  polyring_srcptr ring = param->tbox_params->tbox->ring;
  lazer_init ();
#endif
  if (argc == 2) {
    if (!strcmp (argv[1], "--overflow-domain"))
      return (int)_pace_tbox_batch_domain (UINT32_MAX, 1, 0, 4);
    if (!strcmp (argv[1], "--odd-lambda"))
      return (int)_pace_tbox_batch_domain (0, 0, 0, 3);
    if (!strcmp (argv[1], "--invalid-repetition"))
      return (int)_pace_tbox_batch_domain (0, 0, 2, 4);
    return 2;
  }
  if (argc != 1) return 2;
  polyvec_alloc (z21, ring, 2);
  polyvec_alloc (residual, ring, 1);
  printf ("{\"batch_domains\":[");
  /* The three groups occupy disjoint lambda-sized blocks. The inner helper
   * starts from each group base exactly as the production L2 caller does. */
  for (group = 0; group < 3; group++)
    for (repetition = 0; repetition < 2; repetition++) {
      uint32_t base = _pace_tbox_batch_domain (512, group, 0, 4);
      uint32_t domain = _pace_tbox_batch_domain (base, 0, repetition, 4);
      printf ("%s%u", group || repetition ? "," : "", domain);
    }
  printf ("],\"last_domain\":%u,\"norm_cases\":{",
          _pace_tbox_batch_domain (UINT32_MAX - 1, 0, 1, 4));
  {
    const char *names[] = {"zero", "boundary", "combined_oversize", "z21_only_oversize",
                          "residual_only_oversize", "negative_boundary", "zero_allowance",
                          "individually_small_combined_oversize"};
    const int inputs[][3] = {{0,0,0}, {3,4,25}, {3,4,24}, {6,0,25},
                            {0,6,25}, {-3,-4,25}, {1,0,0}, {4,4,25}};
    for (i = 0; i < 8; i++) {
      set_first (z21, inputs[i][0]); set_first (residual, inputs[i][1]);
      int_set_i64 (bound, inputs[i][2]);
      accepted = _pace_lnp_second_response_within_bound (z21, residual, bound);
      printf ("%s\"%s\":%s", i ? "," : "", names[i], accepted ? "true" : "false");
    }
  }
  set_first (z21, 3); int_set_i64 (bound, 17);
  accepted = _pace_lnp_second_response_within_bound (z21, z21, bound);
  printf (",\"aliased_vectors_counted_twice\":%s", accepted ? "true" : "false");
  set_first (z21, 0); set_first (residual, 0); int_set_i64 (bound, 24);
  int_set_i64 (poly_get_coeff (polyvec_get_elem (z21, 1), polyring_get_deg (ring) - 1), 5);
  accepted = _pace_lnp_second_response_within_bound (z21, residual, bound);
  printf (",\"last_polynomial_oversize\":%s", accepted ? "true" : "false");
  printf ("},");
  for (a = -4; a <= 4; a++)
    for (b = -4; b <= 4; b++)
      for (allowance = 0; allowance <= 64; allowance++) {
        set_first (z21, a); set_first (residual, b); int_set_i64 (bound, allowance);
        accepted = _pace_lnp_second_response_within_bound (z21, residual, bound);
        if (accepted != (a*a + b*b <= allowance)) return 10;
        checks++;
      }
  /* Sixteen squares of 2^62 sum to 2^128. A 128-bit aggregate-first sum
   * would wrap to zero. The remaining-allowance algorithm must reject. */
  polyvec_set_zero (z21); polyvec_set_zero (residual);
  for (i = 0; i < 16; i++)
    int_set_i64 (poly_get_coeff (polyvec_get_elem (z21, 0), i), (int64_t)1 << 62);
  int_set_i64 (bound, 0);
  bound->limbs[0] = UINT64_MAX; bound->limbs[1] = UINT64_MAX;
  accepted = _pace_lnp_second_response_within_bound (z21, residual, bound);
  printf ("\"small_domain_cases\":%u,\"overflow_rejected\":%s,", checks,
          accepted ? "false" : "true");
#ifdef PACE_PORTABLE_ADAPTER
  printf ("\"native_sampler_checked\":false,\"portable_adapter\":true}\n");
#else
  {
    const uint8_t seed[32] = {17};
    INTVEC_T (first, 32, ring->q->nlimbs);
    INTVEC_T (again, 32, ring->q->nlimbs);
    INTVEC_T (other, 32, ring->q->nlimbs);
    int reproducible = 1, distinct = 1;
    set_first (z21, -3); set_first (residual, -4); int_set_i64 (bound, 25);
    polyvec_tocrt (z21); polyvec_tocrt (residual);
    if (!_pace_lnp_second_response_within_bound (z21, residual, bound)) return 13;
    intvec_urandom (first, ring->q, polyring_get_log2q (ring), seed,
                    _pace_tbox_batch_domain (512, 0, 0, 4));
    intvec_urandom (again, ring->q, polyring_get_log2q (ring), seed,
                    _pace_tbox_batch_domain (512, 0, 0, 4));
    reproducible = intvec_eq (first, again);
    for (group = 0; group < 3; group++)
      for (repetition = 0; repetition < 2; repetition++) {
        if (!group && !repetition) continue;
        intvec_urandom (other, ring->q, polyring_get_log2q (ring), seed,
                        _pace_tbox_batch_domain (512, group, repetition, 4));
        distinct &= !intvec_eq (first, other);
      }
    printf ("\"native_sampler_checked\":true,\"portable_adapter\":false,"
            "\"same_domain_reproducible\":%s,\"distinct_domain_vectors\":%s}\n",
            reproducible ? "true" : "false", distinct ? "true" : "false");
    if (!reproducible || !distinct) return 11;
  }
#endif
  polyvec_free (z21); polyvec_free (residual);
  return accepted ? 12 : 0;
}
