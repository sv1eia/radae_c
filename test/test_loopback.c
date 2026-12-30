/*---------------------------------------------------------------------------*\

  test_loopback.c

  End-to-end pipeline check through the public API: encode a run of feature
  frames to IQ (rade_tx), feed the IQ stream (no channel) into the nin-driven
  receiver (rade_rx), and confirm the receiver acquires sync and emits decoded
  feature frames with finite values. Exercises encoder -> OFDM mod -> acquisition
  / sync FSM -> OFDM demod -> decoder through rade_api.

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2024 David Rowe
  BSD-2-Clause (see LICENSE).
*/

#include "rade_api.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(void) {
    rade_initialize();
    struct rade *r = rade_open("", RADE_VERBOSE_0);
    if (!r) { printf("FAIL: rade_open\n"); return 1; }

    int nfeat = rade_n_features_in_out(r);   /* 432 */
    int nmf   = rade_n_tx_out(r);            /* 960 */

    /* A run of TX frames, enough for the receiver to reach sync. */
    const int NFRAMES = 24;
    RADE_COMP *iq = (RADE_COMP *)malloc(sizeof(RADE_COMP) * nmf * NFRAMES);
    float *feats = (float *)malloc(sizeof(float) * nfeat);

    unsigned s = 999u;
    for (int f = 0; f < NFRAMES; f++) {
        for (int i = 0; i < nfeat; i++) {
            s = s * 1103515245u + 12345u;
            feats[i] = 0.3f * (((float)((s >> 16) & 0xffff) / 65535.0f) * 2.0f - 1.0f);
        }
        int n = rade_tx(r, &iq[(size_t)f * nmf], feats);
        if (n != nmf) { printf("FAIL: rade_tx returned %d\n", n); return 1; }
    }

    /* Feed the IQ stream to the receiver, nin samples at a time. */
    float *fout = (float *)malloc(sizeof(float) * nfeat);
    float *eoo  = (float *)malloc(sizeof(float) * rade_n_eoo_bits(r));
    long total = (long)nmf * NFRAMES, pos = 0;
    int got_sync = 0, valid_frames = 0, bad = 0;

    while (1) {
        int nin = rade_nin(r);
        if (pos + nin > total) break;
        int has_eoo = 0;
        int nout = rade_rx(r, fout, &has_eoo, eoo, &iq[pos]);
        pos += nin;
        if (rade_sync(r)) got_sync = 1;
        if (nout > 0) {
            valid_frames++;
            for (int i = 0; i < nout; i++) if (!isfinite(fout[i])) bad++;
        }
    }

    printf("loopback: frames_tx=%d sync=%s valid_rx_frames=%d snr3k=%d dB nonfinite=%d\n",
           NFRAMES, got_sync ? "yes" : "no", valid_frames, (int)rade_snrdB_3k_est(r), bad);

    free(iq); free(feats); free(fout); free(eoo);
    rade_close(r); rade_finalize();

    if (!got_sync)      { printf("FAIL: receiver never synced\n"); return 1; }
    if (valid_frames == 0) { printf("FAIL: no decoded frames\n"); return 1; }
    if (bad)            { printf("FAIL: non-finite decoded features\n"); return 1; }
    printf("PASS\n");
    return 0;
}
