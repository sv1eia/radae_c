/*---------------------------------------------------------------------------*\

  test_rx_protect_v2.c

  Gates for the protections of the RADE V2 receiver, over the public API:

    tune      : a signal +/-62.5 Hz off (one carrier) must not sync, and
                rade_mistune() must report the direction; +/-20 Hz must sync.
    nonfinite : one NaN input sample must only cause a short dropout.
    drift     : a -125 ppm sample clock offset must be tracked over a long over,
                with the data symbols still correct at the end.

  Usage: test_rx_protect_v2 <tune|nonfinite|drift> <features.f32>

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "rade_api.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define FS 8000.0

static int bit_at(long mf) { return (int)((((unsigned long)mf * 2654435761UL) >> 13) & 1UL); }

/* Loop the feature file for n_mf modem frames; one known data bit per frame. */
static RADE_COMP *make_tx(const char *path, int n_mf, long *n_out) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long nfl = ftell(f) / 4; rewind(f);
    float *feat = (float *)malloc((size_t)nfl * 4);
    if (!feat || fread(feat, 4, (size_t)nfl, f) != (size_t)nfl) exit(2);
    fclose(f);
    struct rade *r = rade_open("", RADE_PROTOCOL_V2 | RADE_VERBOSE_0);
    int fin = rade_n_features_in_out(r), ntx = rade_n_tx_out(r);
    long blocks = nfl / fin, n = 0;
    RADE_COMP *iq = (RADE_COMP *)calloc((size_t)n_mf * ntx, sizeof(RADE_COMP));
    for (int k = 0; k < n_mf; k++) {
        /* forwards then backwards, so the features have no jump at the loop point */
        long b = k % (2 * blocks); if (b >= blocks) b = 2 * blocks - 1 - b;
        rade_tx_set_data_symbol(r, bit_at(k) ? 1.0f : -1.0f);
        n += rade_tx(r, &iq[n], &feat[b * fin]);
    }
    rade_close(r); free(feat);
    *n_out = n;
    return iq;
}

typedef struct { long frames; int sync_calls, n_up, n_down, late_err, late_n; float ppm; } result;

static result receive(const RADE_COMP *iq, long n) {
    result q; memset(&q, 0, sizeof(q));
    struct rade *r = rade_open("", RADE_PROTOCOL_V2 | RADE_VERBOSE_0);
    float feat[4 * 36];
    float *sym = (float *)malloc(sizeof(float) * (size_t)(n / 320 + 16));
    long p = 0;
    while (p + rade_nin(r) <= n) {
        int nin = rade_nin(r);
        if (rade_rx(r, feat, NULL, NULL, (RADE_COMP *)&iq[p]) > 0) sym[q.frames++] = rade_rx_get_data_symbol(r);
        p += nin;
        q.sync_calls += rade_sync(r) ? 1 : 0;
        int m = rade_mistune(r);
        if (m > 0) q.n_up++;
        if (m < 0) q.n_down++;
    }
    q.ppm = rade_clock_offset_ppm(r);
    /* bit errors over the last 200 frames, at the best alignment */
    q.late_n = 200; q.late_err = 200;
    for (long a = -60; q.frames > 400 && a <= 60; a++) {
        int e = 0;
        for (long i = q.frames - 200; i < q.frames; i++) e += (sym[i] > 0.0f) != bit_at(i + a);
        if (e < q.late_err) q.late_err = e;
    }
    rade_close(r); free(sym);
    return q;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <tune|nonfinite|drift> <features.f32>\n", argv[0]); return 2; }
    int fail = 0; long n;

    if (!strcmp(argv[1], "tune")) {
        static const double off[] = { 62.5, -62.5, 20.0, -20.0 };
        RADE_COMP *iq = make_tx(argv[2], 250, &n), *y = (RADE_COMP *)malloc(sizeof(RADE_COMP) * (size_t)n);
        for (int k = 0; k < 4; k++) {
            for (long i = 0; i < n; i++) {
                double a = 2.0 * M_PI * off[k] * (double)i / FS, c = cos(a), s = sin(a);
                y[i].real = (float)(iq[i].real * c - iq[i].imag * s);
                y[i].imag = (float)(iq[i].real * s + iq[i].imag * c);
            }
            result q = receive(y, n);
            int ok = (k == 0) ? (q.frames == 0 && q.n_up > 50 && q.n_down == 0)
                   : (k == 1) ? (q.frames == 0 && q.n_down > 50 && q.n_up == 0)
                              : (q.frames > 230 && q.n_up == 0 && q.n_down == 0);
            printf("tune %+6.1f Hz: frames=%ld up=%d down=%d  %s\n", off[k], q.frames, q.n_up, q.n_down, ok ? "OK" : "FAIL");
            fail |= !ok;
        }
        free(iq); free(y);
    } else if (!strcmp(argv[1], "nonfinite")) {
        RADE_COMP *iq = make_tx(argv[2], 500, &n);
        volatile float zero = 0.0f;
        iq[n / 4].real = zero / zero;
        iq[n / 2].imag = 1.0f / zero;
        result q = receive(iq, n);
        fail = !(q.frames > 480 && q.late_err == 0);
        printf("nonfinite: frames=%ld/500 late bit errors=%d/%d  %s\n", q.frames, q.late_err, q.late_n, fail ? "FAIL" : "OK");
        free(iq);
    } else {
        /* resample by 1 - 125 ppm with a windowed sinc: 300 samples of drift */
        const double step = 1.0 - 125E-6; const int H = 12;
        RADE_COMP *iq = make_tx(argv[2], 5000, &n);
        long m = (long)((double)(n - 2 * H) / step) - H;
        RADE_COMP *y = (RADE_COMP *)calloc((size_t)m, sizeof(RADE_COMP));
        for (long i = H; i < m; i++) {
            double t = (double)i * step; long k0 = (long)t; double fr = t - (double)k0, re = 0, im = 0;
            for (int j = 1 - H; j <= H; j++) {
                if (k0 + j < 0 || k0 + j >= n) continue;
                double d = (double)j - fr, w = cos(M_PI * d / (2.0 * H));
                double h = (fabs(d) < 1e-9) ? 1.0 : sin(M_PI * d) / (M_PI * d) * w * w;
                re += h * iq[k0 + j].real; im += h * iq[k0 + j].imag;
            }
            y[i].real = (float)re; y[i].imag = (float)im;
        }
        result q = receive(y, m);
        fail = !(q.frames > 4950 && q.late_err <= 2 && fabsf(fabsf(q.ppm) - 125.0f) < 15.0f);
        printf("drift: frames=%ld/5000 late bit errors=%d/%d clock offset=%.0f ppm  %s\n",
               q.frames, q.late_err, q.late_n, q.ppm, fail ? "FAIL" : "OK");
        free(iq); free(y);
    }
    printf("test_rx_protect_v2: %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
