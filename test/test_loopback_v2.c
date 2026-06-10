/*---------------------------------------------------------------------------*\

  test_loopback_v2.c

  End-to-end gate (ctest): drive a full V2 transmit->receive loop through
  the public API with deterministic features (no vocoder, no data files), and
  confirm the receiver acquires, decodes frames, and detects the EOO. The
  numerical E2E quality (loss within tolerance of tx2.py/rx2.py) is validated
  separately by tools/rade_exerciser + loss.py; this ctest is the self-contained
  "the public-API V2 path runs and syncs" gate (V2 analogue of test_loopback).

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "rade_api.h"
#include <stdio.h>
#include <stdlib.h>

#define NB 36

int main(void) {
    rade_initialize();
    struct rade *r = rade_open("", RADE_PROTOCOL_V2);
    if (!r) { printf("rade_open(V2) failed\n"); return 1; }

    int nfin = rade_n_features_in_out(r);   /* 144 = 4 frames * 36 */
    int ntx  = rade_n_tx_out(r);            /* 320 */
    int neoo = rade_n_tx_eoo_out(r);        /* 960 */
    int n_mf = 40, flush = 10;

    float *feat = (float *)malloc(sizeof(float) * (size_t)n_mf * nfin);
    unsigned s = 7;
    for (int i = 0; i < n_mf * nfin; i++) {
        s = s * 1103515245u + 12345u;
        feat[i] = ((s >> 8) % 2000) / 1000.0f - 1.0f;   /* feature content is arbitrary */
    }

    long iq_cap = (long)n_mf * ntx + neoo + (long)flush * ntx;
    RADE_COMP *iq = (RADE_COMP *)malloc(sizeof(RADE_COMP) * (size_t)iq_cap);
    long iqn = 0;
    for (int mf = 0; mf < n_mf; mf++) iqn += rade_tx(r, &iq[iqn], &feat[(long)mf * nfin]);
    iqn += rade_tx_eoo(r, &iq[iqn]);
    for (long i = 0; i < (long)flush * ntx; i++) { iq[iqn + i].real = 0; iq[iqn + i].imag = 0; }
    iqn += (long)flush * ntx;

    float *out = (float *)malloc(sizeof(float) * (size_t)(n_mf + 64) * nfin);
    long outn = 0, prx = 0;
    int decoded = 0, eoo = 0, sync = 0;
    float eb[256];
    while (prx + rade_nin(r) <= iqn) {
        int nin = rade_nin(r), he = 0;
        int nf = rade_rx(r, &out[outn], &he, eb, &iq[prx]);
        prx += nin;
        if (nf > 0) { outn += nf; decoded += nf / NB; }
        if (he) eoo++;
        if (rade_sync(r)) sync = 1;
    }

    rade_close(r);
    rade_finalize();
    printf("loopback_v2: decoded_frames=%d sync=%d eoo=%d\n", decoded, sync, eoo);
    int ok = sync && (decoded > 0) && (eoo > 0);
    printf("test_loopback_v2: %s\n", ok ? "PASS" : "FAIL");
    free(feat); free(iq); free(out);
    return ok ? 0 : 1;
}
