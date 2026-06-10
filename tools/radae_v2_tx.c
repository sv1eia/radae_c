/*---------------------------------------------------------------------------*\

  radae_v2_tx.c

  RADE V2 transmitter CLI over the public API: reads features (36 float32/frame,
  e.g. from lpcnet_demo -features), runs the V2 transmitter, and writes rate-Fs
  complex IQ samples (interleaved float32 I,Q) including the EOO frame, to a file.

  Usage: radae_v2_tx <features_in.f32> <tx.iqf32>

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "rade_api.h"
#include <stdio.h>
#include <stdlib.h>

#define NB 36

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <features_in.f32> <tx.iqf32>\n", argv[0]); return 2; }
    rade_initialize();

    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    fseek(fi, 0, SEEK_END); long nb = ftell(fi); fseek(fi, 0, SEEK_SET);
    int nframes = (int)(nb / 4) / NB;
    float *feat = (float *)malloc(sizeof(float) * (size_t)nframes * NB);
    if ((int)fread(feat, sizeof(float), (size_t)nframes * NB, fi) != nframes * NB) { fprintf(stderr, "short read\n"); return 2; }
    fclose(fi);

    struct rade *r = rade_open("", RADE_PROTOCOL_V2);
    if (!r) { fprintf(stderr, "rade_open(V2) failed\n"); return 2; }
    int nfin = rade_n_features_in_out(r), fpmf = nfin / NB, ntx = rade_n_tx_out(r), neoo = rade_n_tx_eoo_out(r);
    int n_mf = nframes / fpmf;

    long cap = (long)n_mf * ntx + neoo;
    RADE_COMP *iq = (RADE_COMP *)malloc(sizeof(RADE_COMP) * (size_t)cap);
    long iqn = 0;
    for (int mf = 0; mf < n_mf; mf++) iqn += rade_tx(r, &iq[iqn], &feat[(long)mf * nfin]);
    iqn += rade_tx_eoo(r, &iq[iqn]);

    FILE *fo = fopen(argv[2], "wb");
    if (fo) { fwrite(iq, sizeof(RADE_COMP), (size_t)iqn, fo); fclose(fo); }
    fprintf(stderr, "radae_v2_tx: %d feature frames -> %ld IQ samples (%d modem frames + eoo)\n",
            nframes, iqn, n_mf);

    rade_close(r);
    free(feat); free(iq);
    rade_finalize();
    return 0;
}
