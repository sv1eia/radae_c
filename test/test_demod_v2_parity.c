/*---------------------------------------------------------------------------*\

  test_demod_v2_parity.c

  Parity gate for the RADE V2 demodulator and EOO detector:

    (a) Demod: clean modem-frame IQ -> radc_demod_v2_frame -> z_hat, vs Python
        model.receiver(run_decoder=False). Pure DSP (CP-remove/DFT/phase/demap)
        with bit-exact Wfwd, so the tolerance is tight (float32 DFT accumulation).
    (b) EOO: per-symbol channel-sparsity corr vs _detect_eoo (double-precision
        M-point FFTs match numpy float64 np.fft).

  Usage: test_demod_v2_parity <golden_dir>   (default test/ref/v2)

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "radc_demod_v2.h"
#include "radc_modem_v2.h"
#include "radc_const_v2.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static float *load(const char *dir, const char *name, int *nfloats) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.f32", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END); long nb = ftell(f); fseek(f, 0, SEEK_SET);
    int n = (int)(nb / (long)sizeof(float));
    float *b = (float *)malloc(sizeof(float) * (size_t)n);
    if ((int)fread(b, sizeof(float), (size_t)n, f) != n) { fclose(f); free(b); return NULL; }
    fclose(f);
    *nfloats = n;
    return b;
}

int main(int argc, char **argv) {
    const char *dir = (argc > 1) ? argv[1] : "test/ref/v2";
    const int LD = RADC_V2_LATENT_DIM;   /* 56 */
    const int NMF = RADC_V2_NMF;         /* 320 complex */
    const int M = RADC_V2_M;             /* 128 */

    int n_rxi, n_zh, n_rxtd, n_corr;
    float *rxi  = load(dir, "demod_v2_rxi",  &n_rxi);
    float *zhg  = load(dir, "demod_v2_zhat", &n_zh);
    float *rxtd = load(dir, "eoo_v2_rxtd",   &n_rxtd);
    float *corrg = load(dir, "eoo_v2_corr",  &n_corr);
    if (!rxi || !zhg || !rxtd || !corrg) return 2;

    radc_modem_v2 m; radc_modem_v2_init(&m);
    int fail = 0;

    /* (a) demod */
    {
        int nsteps = n_zh / LD;
        if (n_rxi != nsteps * NMF * 2 || n_zh != nsteps * LD) {
            fprintf(stderr, "demod size mismatch\n"); return 2;
        }
        double se = 0, ss = 0, maxe = 0;
        float zc[RADC_V2_LATENT_DIM];
        for (int k = 0; k < nsteps; k++) {
            radc_demod_v2_frame(&m, zc, (const radc_cf *)&rxi[k * NMF * 2],
                                RADC_V2_TIME_OFFSET, RADC_V2_CORRECT_TIME_OFFSET);
            for (int i = 0; i < LD; i++) {
                double e = fabs((double)zc[i] - (double)zhg[k * LD + i]);
                se += e * e; ss += (double)zhg[k * LD + i] * zhg[k * LD + i];
                if (e > maxe) maxe = e;
            }
        }
        double rel_rms = sqrt(se / (ss + 1e-30));
        int ok = rel_rms <= 1e-4;
        printf("(a) demod z_hat : nsteps=%d rel_rms=%.3e max_abs=%.3e  %s\n", nsteps, rel_rms, maxe, ok ? "OK" : "FAIL");
        fail |= !ok;
    }

    /* (b) EOO corr */
    {
        int n = n_corr;
        if (n_rxtd != n * M * 2) { fprintf(stderr, "eoo size mismatch\n"); return 2; }
        double maxe = 0;
        for (int k = 0; k < n; k++) {
            float c = radc_demod_v2_eoo_corr(&m, (const radc_cf *)&rxtd[k * M * 2]);
            double e = fabs((double)c - (double)corrg[k]);
            if (e > maxe) maxe = e;
        }
        int ok = maxe <= 1e-4;
        printf("(b) EOO corr    : n=%d max_abs=%.3e  %s\n", n, maxe, ok ? "OK" : "FAIL");
        fail |= !ok;
    }

    free(rxi); free(zhg); free(rxtd); free(corrg);
    printf("test_demod_v2: %s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
