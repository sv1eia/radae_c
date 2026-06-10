/*---------------------------------------------------------------------------*\

  test_concurrency_v2.c

  Concurrency / re-entrancy gate (REQUIREMENT B.5): run several RADE
  streams - a mix of V1 and V2 - truly in parallel on separate OS threads, each
  with its own rade_open() handle and its own buffers, and confirm every thread's
  decoded output is BIT-IDENTICAL to the same loopback run single-threaded. A
  bit-exact match proves there is no shared mutable state being corrupted across
  concurrent handles (only the const weight tables are shared). Pairs with a
  ThreadSanitizer build for race detection.

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "rade_api.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#define NB 36

/* One full TX->RX loopback through the public API for the given protocol.
   Deterministic (no RNG in the C path), so the result is reproducible. */
static void run_loopback(int protocol, double *checksum, int *frames) {
    struct rade *r = rade_open("", (protocol == 2) ? RADE_PROTOCOL_V2 : 0);
    int nfin = rade_n_features_in_out(r);
    int ntx  = rade_n_tx_out(r);
    int neoo = rade_n_tx_eoo_out(r);
    int n_mf  = (protocol == 2) ? 40 : 24;
    int flush = (protocol == 2) ? 10 : 3;

    float *feat = (float *)malloc(sizeof(float) * (size_t)n_mf * nfin);
    unsigned s = (protocol == 2) ? 7u : 99u;          /* distinct per protocol */
    for (int i = 0; i < n_mf * nfin; i++) {
        s = s * 1103515245u + 12345u;
        feat[i] = ((s >> 8) % 2000) / 1000.0f - 1.0f;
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
    float eb[256];
    while (prx + rade_nin(r) <= iqn) {
        int nin = rade_nin(r), he = 0;
        int nf = rade_rx(r, &out[outn], &he, eb, &iq[prx]);
        prx += nin;
        if (nf > 0) outn += nf;
    }

    double cs = 0.0;
    for (long i = 0; i < outn; i++) cs += (double)out[i] * (double)((i % 97) + 1);
    *checksum = cs;
    *frames = (int)(outn / NB);

    rade_close(r);
    free(feat); free(iq); free(out);
}

typedef struct { int protocol; double checksum; int frames; } result_t;
static void *worker(void *arg) {
    result_t *res = (result_t *)arg;
    run_loopback(res->protocol, &res->checksum, &res->frames);
    return NULL;
}

int main(void) {
    rade_initialize();

    /* single-thread references */
    double ref_cs[2]; int ref_f[2];
    run_loopback(1, &ref_cs[0], &ref_f[0]);
    run_loopback(2, &ref_cs[1], &ref_f[1]);
    printf("reference  V1: frames=%d cs=%.8e\n", ref_f[0], ref_cs[0]);
    printf("reference  V2: frames=%d cs=%.8e\n", ref_f[1], ref_cs[1]);

    /* concurrent: a mix of V1 and V2 streams on separate threads */
    #define NT 6
    int protos[NT] = { 2, 1, 2, 2, 1, 2 };
    pthread_t th[NT];
    result_t res[NT];
    for (int i = 0; i < NT; i++) { res[i].protocol = protos[i]; pthread_create(&th[i], NULL, worker, &res[i]); }
    for (int i = 0; i < NT; i++) pthread_join(th[i], NULL);

    int ok = 1;
    for (int i = 0; i < NT; i++) {
        int idx = (res[i].protocol == 2) ? 1 : 0;
        int match = (res[i].frames == ref_f[idx]) && (res[i].checksum == ref_cs[idx]);
        printf("thread %d  V%d: frames=%d cs=%.8e  %s\n",
               i, res[i].protocol, res[i].frames, res[i].checksum, match ? "MATCH" : "MISMATCH");
        ok &= match;
    }

    rade_finalize();
    printf("test_concurrency_v2: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
