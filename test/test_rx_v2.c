/*---------------------------------------------------------------------------*\

  test_rx_v2.c

  Gate for the RADE V2 receiver state machine. Runs the full C receiver
  over the same receive signal rx2.py decoded (test/ref/v2/rx_v2.f32, no BPF,
  timing-adjust off) and compares against rx2.py golden traces:

    - per-symbol state (idle/sync)            : must match exactly (deterministic FSM)
    - number of decoded latents (n_acq frames): must match exactly
    - decoded latent stream z_hat             : rel-RMS gate (acq+sync+frame-sync+demod
                                                are DSP, so this is tight; the IIR
                                                timing/freq tracking adds tiny drift)

  The decoder (z_hat -> features) is validated separately; here the C
  receiver also runs it (exercising the full path), but the gate is on z_hat.

  Usage: test_rx_v2 <golden_dir>   (default test/ref/v2)
  Needs rx_v2.f32, rx_v2_state.i16, rx_v2_zhat.f32 in golden_dir.

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "radc_rx_v2.h"
#include "radc_const_v2.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

static void *load(const char *dir, const char *name, long *nbytes) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END); long nb = ftell(f); fseek(f, 0, SEEK_SET);
    void *b = malloc((size_t)nb);
    if (!b || fread(b, 1, (size_t)nb, f) != (size_t)nb) { fclose(f); free(b); return NULL; }
    fclose(f);
    *nbytes = nb;
    return b;
}

int main(int argc, char **argv) {
    const char *dir = (argc > 1) ? argv[1] : "test/ref/v2";
    const int sym_len = RADC_V2_SYM_LEN, NMF = RADC_V2_NMF, LD = RADC_V2_LATENT_DIM;

    long nb_rx, nb_state, nb_zh;
    float   *rx     = (float *)  load(dir, "rx_v2.f32",       &nb_rx);
    int16_t *g_state = (int16_t *)load(dir, "rx_v2_state.i16", &nb_state);
    float   *g_zh   = (float *)  load(dir, "rx_v2_zhat.f32",  &nb_zh);
    if (!rx || !g_state || !g_zh) return 2;

    int nsamp = (int)(nb_rx / (long)(2 * sizeof(float)));
    nsamp = NMF * (nsamp / NMF);
    int sl = (int)(nb_state / 2);
    int n_lat_golden = (int)(nb_zh / 4) / LD;

    static rade_rx_v2_state rx2;
    /* BPF off to match the rx2.py --no_bpf golden trace used by this gate */
    if (rade_rx_v2_init(&rx2, /*agc=*/0, /*bpf_en=*/0) != 0) { fprintf(stderr, "init failed\n"); return 2; }
    /* the golden trace was made with the one-pole timing loop, timing adjustment off
       and no wrong-carrier detector */
    rx2.timing_pi = 0;
    rx2.timing_adj_enable = 0;
    rx2.wrong_k_en = 0;

    float feat[RADC_V2_FRAMES_PER_STEP * RADC_V2_NUM_FEATURES_AUX];
    int state_mismatch = 0, n_lat = 0, nsym = 0;
    double zh_se = 0.0, zh_ss = 0.0, zh_maxe = 0.0;
    /* store decoded latents to compare against the golden stream */
    float *zc = (float *)malloc(sizeof(float) * (size_t)(n_lat_golden + 64) * LD);

    int prx = 0, s = 0;
    while (prx + rade_rx_v2_nin(&rx2) < nsamp) {
        s++;
        int nin = rade_rx_v2_nin(&rx2);
        int entry_state = rx2.state;
        int nframes = rade_rx_v2_process(&rx2, feat, (const radc_cf *)&rx[2 * prx]);
        prx += nin;

        if (s < sl) {
            nsym++;
            if ((int)g_state[s] != entry_state) state_mismatch++;
        }
        if (nframes > 0) {
            if (n_lat < n_lat_golden + 64)
                for (int j = 0; j < LD; j++) zc[n_lat * LD + j] = rx2.az_hat[j];
            n_lat++;
        }
    }

    /* compare decoded latent stream (min of the two counts) */
    int ncmp = (n_lat < n_lat_golden) ? n_lat : n_lat_golden;
    for (int k = 0; k < ncmp * LD; k++) {
        double e = fabs((double)zc[k] - (double)g_zh[k]);
        zh_se += e * e; zh_ss += (double)g_zh[k] * g_zh[k];
        if (e > zh_maxe) zh_maxe = e;
    }
    double zh_rel = sqrt(zh_se / (zh_ss + 1e-30));

    printf("V2 receiver: symbols=%d  n_acq=%d  latents C=%d golden=%d\n",
           nsym, rx2.n_acq, n_lat, n_lat_golden);
    printf("  state mismatches = %d / %d\n", state_mismatch, nsym);
    printf("  z_hat rel_rms = %.3e  max_abs = %.3e\n", zh_rel, zh_maxe);

    int fail = (state_mismatch != 0) || (n_lat != n_lat_golden) || (zh_rel > 1e-2);
    printf("test_rx_v2: %s\n", fail ? "FAIL" : "PASS");
    free(rx); free(g_state); free(g_zh); free(zc);
    return fail ? 1 : 0;
}
