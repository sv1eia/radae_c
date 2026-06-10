/*---------------------------------------------------------------------------*\

  test_sync_v2_parity.c

  Parity gate for the RADE V2 ML frame-sync network (FrameSyncNet). Reads
  the golden latents and the golden sigmoid probabilities dumped from the Python
  FrameSyncNet (tools/dump_dec_v2_parity.py), runs the C rade_frame_sync_v2() on
  each latent, and checks the max absolute probability error.

  This is a small 3-layer MLP (no quantization-noise path), so parity is tight;
  the gate uses an absolute tolerance on the [0,1] sigmoid output.

  Usage: test_sync_v2_parity <z.f32> <golden_prob.f32>

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "radc_sync_v2.h"
#include "radc_const_v2.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s z.f32 golden_prob.f32\n", argv[0]); return 2; }
    const int LD = RADC_V2_LATENT_DIM;   /* 56 */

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

    static RADESync sync;
    init_radesync(&sync, radesync_arrays);

    float *pg = (float *)malloc(sizeof(float) * (size_t)nsteps);
    FILE *fp = fopen(argv[2], "rb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }
    if ((int)fread(pg, sizeof(float), (size_t)nsteps, fp) != nsteps) { fprintf(stderr, "short golden prob\n"); fclose(fp); return 2; }
    fclose(fp);

    double maxe = 0.0;
    for (int k = 0; k < nsteps; k++) {
        float pc = rade_frame_sync_v2(&sync, &z[k * LD], /*arch=*/0);
        double e = fabs((double)pc - (double)pg[k]);
        if (e > maxe) maxe = e;
    }
    printf("V2 frame-sync parity: nsteps=%d max_abs_prob_err=%.3e\n", nsteps, maxe);

    free(z); free(pg);
    if (maxe > 1e-3) { printf("FAIL: max abs prob err %.3e > 1e-3\n", maxe); return 1; }
    printf("PASS\n");
    return 0;
}
