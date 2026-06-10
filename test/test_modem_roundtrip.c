/*---------------------------------------------------------------------------*\

  test_modem_roundtrip.c

  Self-contained DSP check (no Opus, no channel): modulate a random latent
  frame, append the next frame's leading pilot, demodulate, and confirm the
  recovered latent matches the input. Exercises the IDFT/DFT matrices, cyclic
  prefix, pilots, 3-pilot least-squares EQ, coarse magnitude and the latent
  (de)mapping. Uses bottleneck==1 so the path is linear (no PA saturation).

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2024 David Rowe
  BSD-2-Clause (see LICENSE).
*/

#include "radc_modem.h"
#include "radc_mod.h"
#include "radc_demod.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(void) {
    radc_modem m;
    radc_modem_init(&m, /*bottleneck=*/1);

    const int NZ = RADC_NZMF * RADC_LATENT_DIM;   /* 240 latent floats / frame */
    float zA[RADC_NZMF * RADC_LATENT_DIM];
    float zB[RADC_NZMF * RADC_LATENT_DIM];

    /* Deterministic pseudo-random latents in a sane QPSK-ish range. */
    unsigned s = 12345u;
    for (int i = 0; i < NZ; i++) {
        s = s * 1103515245u + 12345u; zA[i] = ((float)((s >> 16) & 0x7fff) / 32767.0f) * 2.0f - 1.0f;
        s = s * 1103515245u + 12345u; zB[i] = ((float)((s >> 16) & 0x7fff) / 32767.0f) * 2.0f - 1.0f;
    }

    /* Two contiguous frames; demod of frame A needs frame B's leading pilot. */
    radc_cf tx[2 * RADC_NMF];
    radc_mod_frame(&m, &tx[0],        zA);
    radc_mod_frame(&m, &tx[RADC_NMF], zB);

    float z_hat[RADC_NZMF * RADC_LATENT_DIM];
    /* Perfectly aligned self-generated frame -> time_offset 0 (not the -16 used
       on real off-air signals). coarse_mag on, as in the deployed receiver. */
    float snr = radc_demod_frame(&m, z_hat, &tx[0], /*time_offset=*/0, /*coarse_mag=*/1);

    double max_err = 0.0, sum2 = 0.0;
    for (int i = 0; i < NZ; i++) {
        double e = fabs((double)z_hat[i] - (double)zA[i]);
        if (e > max_err) max_err = e;
        sum2 += e * e;
    }
    double rms = sqrt(sum2 / NZ);
    printf("modem roundtrip: max_err=%.3e rms=%.3e snr3k=%.2f dB\n", max_err, rms, snr);

    if (max_err > 1e-3) {
        printf("FAIL: recovered latent does not match (max_err %.3e > 1e-3)\n", max_err);
        return 1;
    }
    printf("PASS\n");
    return 0;
}
