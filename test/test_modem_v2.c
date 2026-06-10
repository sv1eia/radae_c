/*---------------------------------------------------------------------------*\

  test_modem_v2.c

  Parity gate: build the RADE V2 OFDM modem (radc_modem_v2) in C and
  compare every setup array against golden vectors dumped from the Python
  reference by tools/dump_modem_v2.py.

  Complex arrays are compared by per-element magnitude error; the gate uses a
  relative tolerance (vs the array's peak magnitude) because the reference builds
  the pilots / EOO via complex64 (float32) matmul + a gain-amplified EOO, so the
  irreducible floor is float32 accumulation noise, not 0.

  Usage: test_modem_v2 <golden_dir>   (default test/ref/v2)

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "radc_modem_v2.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static int load_f32(const char *dir, const char *name, float *buf, int n) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.f32", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "  cannot open %s\n", path); return -1; }
    int got = (int)fread(buf, sizeof(float), (size_t)n, f);
    fclose(f);
    if (got != n) { fprintf(stderr, "  %s: read %d, expected %d\n", path, got, n); return -1; }
    return 0;
}

/* Compare complex array c[n] vs golden interleaved (re,im) file of 2n floats. */
static int cmp_cplx(const char *dir, const char *name, const radc_cf *c, int n, float reltol) {
    float *g = (float *)malloc(sizeof(float) * 2 * (size_t)n);
    if (!g) return 1;
    if (load_f32(dir, name, g, 2 * n)) { free(g); return 1; }
    float maxerr = 0.0f, maxmag = 0.0f;
    for (int i = 0; i < n; i++) {
        float dr = c[i].real - g[2 * i];
        float di = c[i].imag - g[2 * i + 1];
        float e = sqrtf(dr * dr + di * di);
        float mag = sqrtf(g[2 * i] * g[2 * i] + g[2 * i + 1] * g[2 * i + 1]);
        if (e > maxerr) maxerr = e;
        if (mag > maxmag) maxmag = mag;
    }
    float rel = maxerr / (maxmag > 1e-20f ? maxmag : 1e-20f);
    int ok = rel <= reltol;
    printf("  %-9s n=%-5d maxerr=%.3e peakmag=%.3e rel=%.3e  %s\n",
           name, n, maxerr, maxmag, rel, ok ? "OK" : "FAIL");
    free(g);
    return ok ? 0 : 1;
}

static int cmp_real(const char *dir, const char *name, const float *c, int n, float abstol) {
    float *g = (float *)malloc(sizeof(float) * (size_t)n);
    if (!g) return 1;
    if (load_f32(dir, name, g, n)) { free(g); return 1; }
    float maxerr = 0.0f;
    for (int i = 0; i < n; i++) {
        float e = fabsf(c[i] - g[i]);
        if (e > maxerr) maxerr = e;
    }
    int ok = maxerr <= abstol;
    printf("  %-9s n=%-5d maxerr=%.3e %s\n", name, n, maxerr, ok ? "OK" : "FAIL");
    free(g);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    const char *dir = (argc > 1) ? argv[1] : "test/ref/v2";
    const float reltol = 1e-5f;   /* float32 complex64 matmul / EOO-gain floor */

    radc_modem_v2 m;
    radc_modem_v2_init(&m);

    printf("test_modem_v2 (golden_dir=%s, reltol=%.0e)\n", dir, reltol);
    int fail = 0;
    fail |= cmp_real(dir, "w",       m.w,           RADC_V2_NC, 1e-6f);
    fail |= cmp_cplx(dir, "Winv",    &m.Winv[0][0], RADC_V2_NC * RADC_V2_M, reltol);
    fail |= cmp_cplx(dir, "Wfwd",    &m.Wfwd[0][0], RADC_V2_M * RADC_V2_NC, reltol);
    /* freq-domain pilots use distinct names (case-insensitive FS, see dumper) */
    fail |= cmp_cplx(dir, "P_freq",    m.P,    RADC_V2_NC, reltol);
    fail |= cmp_cplx(dir, "Pend_freq", m.Pend, RADC_V2_NC, reltol);
    fail |= cmp_cplx(dir, "p",       m.p,           RADC_V2_M, reltol);
    fail |= cmp_cplx(dir, "pend",    m.pend,        RADC_V2_M, reltol);
    fail |= cmp_cplx(dir, "p_cp",    m.p_cp,        RADC_V2_SYM_LEN, reltol);
    fail |= cmp_cplx(dir, "pend_cp", m.pend_cp,     RADC_V2_SYM_LEN, reltol);
    fail |= cmp_cplx(dir, "eoo_v2",  m.eoo_v2,      RADC_V2_NEOO, reltol);

    printf("test_modem_v2: %s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
