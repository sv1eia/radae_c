/*---------------------------------------------------------------------------*\

  test_enc_v2_parity.c

  Parity gate for the RADE V2 neural encoder graph. Reads the feature
  input and the golden latent dumped from the Python stateful V2 encoder
  (tools/dump_enc_v2_parity.py, quantization noise n() disabled), runs the C V2
  encoder on the identical input one frames_per_step chunk at a time, and checks
  the relative RMS error.

  As with V1 (test_enc_parity), exact bit-parity is NOT expected: the deep
  GRU/Conv graph accumulates in a different order under Opus (SSE2) than under
  PyTorch (MKL). The gate checks a loose relative tolerance; the real graph
  matches to ~1e-4 relative.

  Usage: test_enc_v2_parity <feats.f32> <golden_z.f32>

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "radc_enc_v2.h"
#include "radc_const_v2.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s feats.f32 golden_z.f32\n", argv[0]); return 2; }
    const int FIN = RADC_V2_FRAMES_PER_STEP * RADC_V2_NUM_FEATURES_AUX;   /* 84 */
    const int LD  = RADC_V2_LATENT_DIM;                                   /* 56 */

    /* Read all features, derive NSTEPS = total_floats / 84. */
    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    fseek(fi, 0, SEEK_END); long nbytes = ftell(fi); fseek(fi, 0, SEEK_SET);
    int nfloats = (int)(nbytes / (long)sizeof(float));
    int nsteps = nfloats / FIN;
    if (nsteps <= 0 || nsteps * FIN != nfloats) {
        fprintf(stderr, "feats size %d not a multiple of %d\n", nfloats, FIN); fclose(fi); return 2;
    }
    float *feats = (float *)malloc(sizeof(float) * (size_t)nfloats);
    if ((int)fread(feats, sizeof(float), (size_t)nfloats, fi) != nfloats) { fprintf(stderr, "short feats\n"); fclose(fi); free(feats); return 2; }
    fclose(fi);

    static RADEEncV2 enc;
    static RADEEncV2State st;
    init_radeencv2(&enc, radeencv2_arrays);
    rade_init_encoder_v2(&st);

    float *zc = (float *)malloc(sizeof(float) * (size_t)nsteps * LD);
    for (int k = 0; k < nsteps; k++)
        rade_core_encoder_v2(&st, &enc, &zc[k * LD], &feats[k * FIN], /*arch=*/0);

    int NZ = nsteps * LD;
    float *zg = (float *)malloc(sizeof(float) * (size_t)NZ);
    FILE *fg = fopen(argv[2], "rb");
    if (!fg) { fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }
    if ((int)fread(zg, sizeof(float), (size_t)NZ, fg) != NZ) { fprintf(stderr, "short golden z\n"); fclose(fg); return 2; }
    fclose(fg);

    double se = 0.0, ss = 0.0, maxe = 0.0, maxabs = 0.0;
    for (int i = 0; i < NZ; i++) {
        double e = fabs((double)zc[i] - (double)zg[i]);
        se += e * e; ss += (double)zg[i] * zg[i];
        if (e > maxe) maxe = e;
        if (fabs(zg[i]) > maxabs) maxabs = fabs(zg[i]);
    }
    double rel_rms = sqrt(se / (ss + 1e-30));
    printf("V2 encoder parity: nsteps=%d rel_rms_err=%.3e abs_max_err=%.3e (signal max|z|=%.2f)\n",
           nsteps, rel_rms, maxe, maxabs);

    free(feats); free(zc); free(zg);
    if (rel_rms > 1e-2) { printf("FAIL: rel rms err %.3e > 1e-2\n", rel_rms); return 1; }
    printf("PASS\n");
    return 0;
}
