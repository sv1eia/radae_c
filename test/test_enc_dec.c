/*---------------------------------------------------------------------------*\

  test_enc_dec.c

  Smoke test for the neural encoder/decoder graph over the reused Opus DNN
  primitives + generated weights: initialise both models, run the encoder on a
  feature vector to produce a latent, run the decoder on that latent, and check
  the dimensions and that every output is finite. (Numerical parity vs the Python
  reference is a separate golden-vector gate.)

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2024 David Rowe
  BSD-2-Clause (see LICENSE).
*/

#include "radc_enc.h"
#include "radc_dec.h"
#include "radc_const.h"
#include <stdio.h>
#include <math.h>

int main(void) {
    static RADEEnc enc;
    static RADEDec dec;
    if (init_radeenc(&enc, radeenc_arrays) != 0) { printf("FAIL: init_radeenc\n"); return 1; }
    if (init_radedec(&dec, radedec_arrays) != 0) { printf("FAIL: init_radedec\n"); return 1; }

    static RADEEncState est;
    static RADEDecState dst;
    rade_init_encoder(&est);
    rade_init_decoder(&dst);

    const int FIN = RADC_FRAMES_PER_STEP * RADC_NUM_FEATURES_AUX;  /* 4*21 = 84 */
    float feats[RADC_FRAMES_PER_STEP * RADC_NUM_FEATURES_AUX];
    for (int i = 0; i < FIN; i++) feats[i] = 0.05f * (float)((i % 7) - 3);
    /* aux symbol (feature index 20 of each frame) = -1, as the TX injects. */
    for (int f = 0; f < RADC_FRAMES_PER_STEP; f++) feats[f * RADC_NUM_FEATURES_AUX + RADC_NUM_FEATURES] = -1.0f;

    float z[RADC_LATENT_DIM];
    rade_core_encoder(&est, &enc, z, feats, /*arch=*/0, /*bottleneck=*/3);

    int bad = 0;
    double e2 = 0.0;
    for (int i = 0; i < RADC_LATENT_DIM; i++) { if (!isfinite(z[i])) bad++; e2 += z[i]*z[i]; }
    printf("encoder: latent_dim=%d rms=%.4f finite=%s\n",
           RADC_LATENT_DIM, sqrt(e2 / RADC_LATENT_DIM), bad ? "NO" : "yes");

    float fout[DEC_OUTPUT_OUT_SIZE];
    rade_core_decoder(&dst, &dec, fout, z, /*arch=*/0);
    for (int i = 0; i < DEC_OUTPUT_OUT_SIZE; i++) if (!isfinite(fout[i])) bad++;
    printf("decoder: out_dim=%d (expect %d = %d*%d) finite=%s\n",
           DEC_OUTPUT_OUT_SIZE, RADC_FRAMES_PER_STEP * RADC_NUM_FEATURES_AUX,
           RADC_FRAMES_PER_STEP, RADC_NUM_FEATURES_AUX, bad ? "NO" : "yes");

    if (bad) { printf("FAIL: non-finite outputs\n"); return 1; }
    printf("PASS\n");
    return 0;
}
