/*---------------------------------------------------------------------------*\

  test_tx_v2_parity.c

  Parity gate for the RADE V2 transmitter. Compares against golden vectors
  from RADEv2Transmitter (tools/dump_tx_v2.py), in three checks:

    (a) Modulator isolation: feed the golden latents z to radc_mod_v2_frame and
        compare the IQ to the Python transmit_frame output. Pure DSP (QPSK/IDFT/CP)
        with bit-exact pilots/Winv, so the tolerance is tight.
    (b) Full TX: feed the 36-float features to rade_tx_v2_process (encoder +
        modulator) and compare to the Python IQ. Dominated by the C-vs-Python
        encoder (Opus SSE2 vs PyTorch MKL), so a relative-RMS gate < 3% is used
        (matching the upstream radae_nopy_v2_tx criterion).
    (c) EOO: rade_tx_v2_eoo vs the golden eoo_v2 (pure DSP) - max abs diff < 1e-4.

  Usage: test_tx_v2_parity <golden_dir>   (default test/ref/v2)

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "radc_tx_v2.h"
#include "radc_mod_v2.h"
#include "radc_modem_v2.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static float *load(const char *dir, const char *name, int *nfloats_out) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.f32", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END); long nb = ftell(f); fseek(f, 0, SEEK_SET);
    int n = (int)(nb / (long)sizeof(float));
    float *buf = (float *)malloc(sizeof(float) * (size_t)n);
    if ((int)fread(buf, sizeof(float), (size_t)n, f) != n) { fclose(f); free(buf); return NULL; }
    fclose(f);
    *nfloats_out = n;
    return buf;
}

int main(int argc, char **argv) {
    const char *dir = (argc > 1) ? argv[1] : "test/ref/v2";
    const int LD = RADC_V2_LATENT_DIM;          /* 56 */
    const int NMF = RADC_V2_NMF;                 /* 320 complex / modem frame */
    const int NEOO = RADC_V2_NEOO;               /* 960 complex */
    const int FIN = RADC_V2_NZMF * RADC_V2_FRAMES_PER_STEP * RADC_V2_NB_TOTAL_FEATURES; /* 144 */

    int nfe, nz, niq, neoo;
    float *feats = load(dir, "tx_v2_feats", &nfe);
    float *z     = load(dir, "tx_v2_z",     &nz);
    float *iqg   = load(dir, "tx_v2_iq",    &niq);
    float *eoog  = load(dir, "tx_v2_eoo",   &neoo);
    if (!feats || !z || !iqg || !eoog) return 2;

    int nsteps = nz / LD;
    if (nsteps <= 0 || nz != nsteps * LD || niq != nsteps * NMF * 2 ||
        nfe != nsteps * FIN || neoo != NEOO * 2) {
        fprintf(stderr, "size mismatch: nsteps=%d nz=%d niq=%d nfe=%d neoo=%d\n",
                nsteps, nz, niq, nfe, neoo);
        return 2;
    }

    int fail = 0;

    /* (a) Modulator isolation: golden z -> C modulator vs Python IQ. */
    {
        radc_modem_v2 m; radc_modem_v2_init(&m);
        radc_cf frame[RADC_V2_NMF];
        double maxe = 0.0, maxmag = 0.0;
        for (int k = 0; k < nsteps; k++) {
            radc_mod_v2_frame(&m, frame, &z[k * LD]);
            const float *g = &iqg[k * NMF * 2];
            for (int i = 0; i < NMF; i++) {
                double dr = frame[i].real - g[2 * i], di = frame[i].imag - g[2 * i + 1];
                double e = sqrt(dr * dr + di * di);
                double mag = sqrt((double)g[2*i]*g[2*i] + (double)g[2*i+1]*g[2*i+1]);
                if (e > maxe) maxe = e;
                if (mag > maxmag) maxmag = mag;
            }
        }
        double rel = maxe / (maxmag > 1e-20 ? maxmag : 1e-20);
        int ok = rel <= 1e-4;
        printf("(a) modulator   : max_abs=%.3e peak=%.3e rel=%.3e  %s\n", maxe, maxmag, rel, ok ? "OK" : "FAIL");
        fail |= !ok;
    }

    /* (b) Full TX (encoder + modulator): features -> C TX vs Python IQ, rel RMS. */
    {
        rade_tx_v2_state tx; rade_tx_v2_init(&tx, /*auxdata=*/1, /*bpf_en=*/0);
        radc_cf frame[RADC_V2_NMF];
        double se = 0.0, ss = 0.0, maxe = 0.0;
        for (int k = 0; k < nsteps; k++) {
            rade_tx_v2_process(&tx, (RADE_COMP *)frame, &feats[k * FIN]);
            const float *g = &iqg[k * NMF * 2];
            for (int i = 0; i < NMF; i++) {
                double dr = frame[i].real - g[2 * i], di = frame[i].imag - g[2 * i + 1];
                se += dr * dr + di * di;
                ss += (double)g[2*i]*g[2*i] + (double)g[2*i+1]*g[2*i+1];
                double e = sqrt(dr * dr + di * di);
                if (e > maxe) maxe = e;
            }
        }
        double rel_rms = sqrt(se / (ss + 1e-30));
        int ok = rel_rms <= 3e-2;
        printf("(b) full TX     : rel_rms=%.3e (gate 3e-2) max_abs=%.3e  %s\n", rel_rms, maxe, ok ? "OK" : "FAIL");
        fail |= !ok;
    }

    /* (c) EOO frame: C eoo vs Python eoo_v2 (pure DSP). */
    {
        rade_tx_v2_state tx; rade_tx_v2_init(&tx, /*auxdata=*/1, /*bpf_en=*/0);
        radc_cf *eooc = (radc_cf *)malloc(sizeof(radc_cf) * NEOO);
        rade_tx_v2_eoo(&tx, (RADE_COMP *)eooc);
        double maxe = 0.0;
        for (int i = 0; i < NEOO; i++) {
            double dr = eooc[i].real - eoog[2 * i], di = eooc[i].imag - eoog[2 * i + 1];
            double e = sqrt(dr * dr + di * di);
            if (e > maxe) maxe = e;
        }
        int ok = maxe <= 1e-4;
        printf("(c) EOO frame   : max_abs=%.3e (gate 1e-4)  %s\n", maxe, ok ? "OK" : "FAIL");
        fail |= !ok;
        free(eooc);
    }

    free(feats); free(z); free(iqg); free(eoog);
    printf("test_tx_v2: %s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
