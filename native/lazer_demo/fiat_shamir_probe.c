/* Test-only: include the exact production helpers, never an alternative hash. */
#include "lazer.h"
#include "python/demo/demo_params.h"
#include "pace_fs_helpers.h"

static void
print_digest (const char *name, const uint8_t digest[32], int comma)
{
  unsigned int i;
  printf ("%s\"%s\":\"", comma ? "," : "", name);
  for (i = 0; i < 32; i++) printf ("%02x", digest[i]);
  printf ("\"");
}

int
main (void)
{
  polyring_srcptr ring = param->tbox_params->tbox->ring;
  polyvec_t vectors[4];
  uint8_t projection[32], batch[32], result[32], canonical[32], alias[32];
  const char *names[3] = { "z3", "z4", "tg" };
  unsigned int i, k, d = polyring_get_deg (ring);
  int64_t value;
  int good = 1;
  INT_T (one, ring->q->nlimbs);
  int_set_one (one);
  lazer_init ();
  for (i = 0; i < 32; i++) projection[i] = (uint8_t)i;
  for (i = 0; i < 4; i++)
    {
      polyvec_alloc (vectors[i], ring, 1);
      polyvec_set_zero (vectors[i]);
      for (k = 0; k < d; k++)
        {
          value = (int64_t)(i + 1) * (k + 1) * (k % 2 ? -1 : 1);
          int_set_i64 (poly_get_coeff (polyvec_get_elem (vectors[i], 0), k), value);
        }
    }
  _pace_fs_batch_seed (batch, projection, vectors[0], vectors[1], vectors[2]);
  printf ("{\"modulus\":%lld,\"degree\":%u,\"digests\":{",
          (long long)int_get_i64 (ring->q), d);
  print_digest ("batch", batch, 0);
  _pace_fs_quad_seed (result, batch, vectors[3]);
  print_digest ("quad", result, 1);
  memcpy (alias, batch, 32);
  _pace_fs_quad_seed (alias, alias, vectors[3]);
  good &= memcmp (alias, result, 32) == 0;
  for (i = 0; i < 4; i++)
    {
      int_ptr coefficient = poly_get_coeff (polyvec_get_elem (vectors[i], 0), 1);
      int_add (coefficient, coefficient, one);
      if (i < 3)
        _pace_fs_batch_seed (result, projection, vectors[0], vectors[1], vectors[2]);
      else
        _pace_fs_quad_seed (result, batch, vectors[3]);
      print_digest (i < 3 ? names[i] : "h", result, 1);
      int_sub (coefficient, coefficient, one);
    }
  _pace_fs_batch_seed (result, projection, NULL, vectors[1], vectors[2]);
  print_digest ("no_z3", result, 1);
  _pace_fs_batch_seed (result, projection, vectors[0], NULL, vectors[2]);
  print_digest ("no_z4", result, 1);
  _pace_fs_batch_seed (result, projection, NULL, NULL, vectors[2]);
  print_digest ("no_responses", result, 1);
  /* Negative and positive representatives must hash identically, without
   * changing the caller's coefficient (the equations still use it later). */
  {
    int_ptr coefficient = poly_get_coeff (polyvec_get_elem (vectors[0], 0), 1);
    good &= int_get_i64 (coefficient) == -2;
    int_add (coefficient, coefficient, ring->q);
    _pace_fs_batch_seed (canonical, projection, vectors[0], vectors[1], vectors[2]);
    good &= memcmp (canonical, batch, 32) == 0;
    good &= int_get_i64 (coefficient) == int_get_i64 (ring->q) - 2;
  }
  for (i = 0; i < 32; i++) good &= projection[i] == (uint8_t)i;
  memcpy (alias, projection, 32);
  _pace_fs_batch_seed (alias, alias, vectors[0], vectors[1], vectors[2]);
  good &= memcmp (alias, batch, 32) == 0;
  printf ("},\"layout\":{\"degree\":%u,\"bits\":%u,\"tB_count\":%u,"
          "\"tg_start\":%u,\"h_count\":%u},\"canonical_and_nonmutating\":%s}\n",
          d, polyring_get_log2q (ring),
          param->tbox_params->tbox->l + param->tbox_params->tbox->lext,
          param->tbox_params->quad_eval->quad_eval->l,
          param->tbox_params->quad_eval->lambda / 2, good ? "true" : "false");
  for (i = 0; i < 4; i++) polyvec_free (vectors[i]);
  return good ? 0 : 1;
}
