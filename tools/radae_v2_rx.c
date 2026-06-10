/*---------------------------------------------------------------------------*\

  radae_v2_rx.c

  RADE V2 receiver CLI over the public API: reads rate-Fs complex IQ samples
  (interleaved float32 I,Q) from a file, runs the V2 receiver, and writes decoded
  features (36 float32/frame) to a file. Used for channel-robustness testing
  (feed it externally-impaired IQ) and as the radae_v2_rx binary the upstream
  radae ctests expect.

  Usage: radae_v2_rx <rx.iqf32> <features_out.f32>

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "rade_api.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <rx.iqf32> <features_out.f32>\n", argv[0]); return 2; }
    rade_initialize();

    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    fseek(fi, 0, SEEK_END); long nb = ftell(fi); fseek(fi, 0, SEEK_SET);
    long nsamp = nb / (long)(2 * sizeof(float));
    RADE_COMP *iq = (RADE_COMP *)malloc(sizeof(RADE_COMP) * (size_t)nsamp);
    if ((long)fread(iq, sizeof(RADE_COMP), (size_t)nsamp, fi) != nsamp) { fprintf(stderr, "short read\n"); return 2; }
    fclose(fi);

    struct rade *r = rade_open("", RADE_PROTOCOL_V2);
    if (!r) { fprintf(stderr, "rade_open(V2) failed\n"); return 2; }
    int nfout = rade_n_features_in_out(r);

    long cap = (nsamp / rade_nin(r) + 16) * nfout;
    float *out = (float *)malloc(sizeof(float) * (size_t)cap);
    long outn = 0, prx = 0;
    int decoded = 0, eoo = 0, sync_seen = 0, best_snr = -100;
    float eb[256];
    while (prx + rade_nin(r) <= nsamp) {
        int nin = rade_nin(r), he = 0;
        int nf = rade_rx(r, &out[outn], &he, eb, &iq[prx]);
        prx += nin;
        if (nf > 0) { outn += nf; decoded += nf / 36; }
        if (he) eoo++;
        if (rade_sync(r)) { sync_seen = 1; int s = rade_snrdB_3k_est(r); if (s > best_snr) best_snr = s; }
    }

    FILE *fo = fopen(argv[2], "wb");
    if (fo) { fwrite(out, sizeof(float), (size_t)outn, fo); fclose(fo); }
    fprintf(stderr, "radae_v2_rx: in %ld samples -> %d feature frames, sync=%d eoo=%d peak_snr=%d dB\n",
            nsamp, decoded, sync_seen, eoo, best_snr);

    rade_close(r);
    free(iq); free(out);
    rade_finalize();
    return 0;
}
