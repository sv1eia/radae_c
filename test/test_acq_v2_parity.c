/*---------------------------------------------------------------------------*\

  test_acq_v2_parity.c

  Parity gate for the RADE V2 acquisition front-end. Replays the receive
  signal one symbol at a time (fixed nin = sym_len, gain = 1, no BPF - matching
  rx2.py run with --no_bpf and timing-adjust disabled) and compares the per-symbol
  acquisition quantities against golden traces from rx2.py / RADEv2Receiver:

    Ry_smooth   (--write_Ry_smooth, complex64 [sl, sym_len])
    delta_hat_g (--write_delta_hat_g, float32 [sl])
    sig_det     (--write_sig_det, int16 [sl])
    snr_est_dB  (--write_snr_est, float32 [sl])

  These are computed every symbol in _detect_signal independent of the state
  machine, so they match the reference closely (DSP tolerance; the float32
  complex-dot accumulation order differs slightly from numpy). Ry_max is derived
  from Ry_smooth (rx2.py does not write it). Index 0 of each log is the initial
  zero state (no symbol processed), matching rx2.py's 1-based symbol counter.

  Usage: test_acq_v2_parity <golden_dir>   (default test/ref/v2)
  Golden dir must contain rx_v2.f32 and acq_v2_{rysmooth.c64,dhg.f32,sigdet.i16,snr.f32}.

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "radc_acq_v2.h"
#include "radc_modem_v2.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

static void *load(const char *dir, const char *name, long *nbytes_out) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END); long nb = ftell(f); fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)nb);
    if (!buf || fread(buf, 1, (size_t)nb, f) != (size_t)nb) { fclose(f); free(buf); return NULL; }
    fclose(f);
    *nbytes_out = nb;
    return buf;
}

int main(int argc, char **argv) {
    const char *dir = (argc > 1) ? argv[1] : "test/ref/v2";
    const int sym_len = RADC_V2_SYM_LEN;   /* 160 */
    const int NMF = RADC_V2_NMF;            /* 320 */

    long nb_rx, nb_rys, nb_dhg, nb_sig, nb_snr;
    float *rx     = (float *)load(dir, "rx_v2.f32",          &nb_rx);
    float *g_rys  = (float *)load(dir, "acq_v2_rysmooth.c64", &nb_rys);
    float *g_dhg  = (float *)load(dir, "acq_v2_dhg.f32",      &nb_dhg);
    int16_t *g_sig = (int16_t *)load(dir, "acq_v2_sigdet.i16", &nb_sig);
    float *g_snr  = (float *)load(dir, "acq_v2_snr.f32",      &nb_snr);
    if (!rx || !g_rys || !g_dhg || !g_sig || !g_snr) return 2;

    int nsamp = (int)(nb_rx / (long)(2 * sizeof(float)));   /* complex64 */
    nsamp = NMF * (nsamp / NMF);                            /* whole modem frames (rx2.py) */
    int sl = nsamp / sym_len;
    if (nb_dhg != (long)sl * 4 || nb_snr != (long)sl * 4 ||
        nb_sig != (long)sl * 2 || nb_rys != (long)sl * sym_len * 2 * 4) {
        fprintf(stderr, "golden size mismatch (sl=%d): dhg=%ld snr=%ld sig=%ld rys=%ld\n",
                sl, nb_dhg, nb_snr, nb_sig, nb_rys);
        return 2;
    }

    radc_modem_v2 m; radc_modem_v2_init(&m);
    radc_acq_v2 a;   radc_acq_v2_init(&a, &m);

    double rys_maxe = 0.0, snr_maxe = 0.0;
    int dhg_mismatch = 0, sig_mismatch = 0, nsym = 0;

    int nin = sym_len, prx = 0, s = 0;
    while (prx + nin < nsamp) {
        s++;
        const radc_cf *in = (const radc_cf *)&rx[2 * prx];
        prx += nin;

        radc_acq_v2_slide(&a, in, nin, 1.0f);
        radc_acq_v2_autocorr(&a);
        int sig_det, sine_det;
        radc_acq_v2_detect(&a, &sig_det, &sine_det);

        if (s >= sl) continue;
        nsym++;

        /* Ry_smooth row s */
        const float *gr = &g_rys[(long)s * sym_len * 2];
        for (int g = 0; g < sym_len; g++) {
            double dr = a.Ry_smooth[g].real - gr[2 * g];
            double di = a.Ry_smooth[g].imag - gr[2 * g + 1];
            double e = sqrt(dr * dr + di * di);
            if (e > rys_maxe) rys_maxe = e;
        }
        if ((int)lroundf(g_dhg[s]) != a.delta_hat_g) dhg_mismatch++;
        if ((int)g_sig[s] != sig_det) sig_mismatch++;
        double se = fabs((double)a.snr_est_db - (double)g_snr[s]);
        if (se > snr_maxe) snr_maxe = se;
    }

    printf("V2 acquisition parity: symbols=%d\n", nsym);
    printf("  Ry_smooth max_abs_err = %.3e\n", rys_maxe);
    printf("  delta_hat_g mismatches = %d / %d\n", dhg_mismatch, nsym);
    printf("  sig_det     mismatches = %d / %d\n", sig_mismatch, nsym);
    printf("  snr_est     max_abs_err = %.3e dB\n", snr_maxe);

    int fail = (rys_maxe > 1e-3) || (dhg_mismatch != 0) || (sig_mismatch != 0) || (snr_maxe > 0.5);
    printf("test_acq_v2: %s\n", fail ? "FAIL" : "PASS");
    free(rx); free(g_rys); free(g_dhg); free(g_sig); free(g_snr);
    return fail ? 1 : 0;
}
