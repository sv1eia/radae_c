/*---------------------------------------------------------------------------*\

  test_dec_v2_parity.c

  Parity gate for the RADE V2 neural decoder graph. Reads golden latents
  and the golden decoder output features dumped from the Python stateful V2
  decoder (tools/dump_dec_v2_parity.py, quantization noise n() disabled), runs the
  C V2 decoder one latent at a time, and checks the relative RMS error.

  As with the encoder, exact bit-parity is NOT expected (Opus SSE2 vs PyTorch MKL
  accumulation order); the real graph matches to ~1e-4 relative.

  Usage: test_dec_v2_parity <z.f32> <golden_feats.f32>

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "radc_dec_v2.h"
#include "radc_const_v2.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s z.f32 golden_feats.f32\n", argv[0]); return 2; }
    const int LD  = RADC_V2_LATENT_DIM;                                  /* 56 */
    const int FO  = RADC_V2_FRAMES_PER_STEP * RADC_V2_NUM_FEATURES_AUX;  /* 84 */

    FILE *fz = fopen(argv[1], "rb");
    if (!fz) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    fseek(fz, 0, SEEK_END); long nbytes = ftell(fz); fseek(fz, 0, SEEK_SET);
    int nfloats = (int)(nbytes / (long)sizeof(float));
    int nsteps = nfloats / LD;
    if (nsteps <= 0 || nsteps * LD != nfloats) {
        fprintf(stderr, "z size %d not a multiple of %d\n", nfloats, LD); fclose(fz); return 2;
    }
    float *z = (float *)malloc(sizeof(float) * (size_t)nfloats);
    if ((int)fread(z, sizeof(float), (size_t)nfloats, fz) != nfloats) { fprintf(stderr, "short z\n"); fclose(fz); free(z); return 2; }
    fclose(fz);

    static RADEDecV2 dec;
    static RADEDecV2State st;
    init_radedecv2(&dec, radedecv2_arrays);
    rade_init_decoder_v2(&st);

    int NF = nsteps * FO;
    float *fc = (float *)malloc(sizeof(float) * (size_t)NF);
    for (int k = 0; k < nsteps; k++)
        rade_core_decoder_v2(&st, &dec, &fc[k * FO], &z[k * LD], /*arch=*/0);

    float *fg = (float *)malloc(sizeof(float) * (size_t)NF);
    FILE *fg_f = fopen(argv[2], "rb");
    if (!fg_f) { fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }
    if ((int)fread(fg, sizeof(float), (size_t)NF, fg_f) != NF) { fprintf(stderr, "short golden feats\n"); fclose(fg_f); return 2; }
    fclose(fg_f);

    double se = 0.0, ss = 0.0, maxe = 0.0, maxabs = 0.0;
    for (int i = 0; i < NF; i++) {
        double e = fabs((double)fc[i] - (double)fg[i]);
        se += e * e; ss += (double)fg[i] * fg[i];
        if (e > maxe) maxe = e;
        if (fabs(fg[i]) > maxabs) maxabs = fabs(fg[i]);
    }
    double rel_rms = sqrt(se / (ss + 1e-30));
    printf("V2 decoder parity: nsteps=%d rel_rms_err=%.3e abs_max_err=%.3e (signal max|f|=%.2f)\n",
           nsteps, rel_rms, maxe, maxabs);

    free(z); free(fc); free(fg);
    if (rel_rms > 1e-2) { printf("FAIL: rel rms err %.3e > 1e-2\n", rel_rms); return 1; }
    printf("PASS\n");
    return 0;
}
