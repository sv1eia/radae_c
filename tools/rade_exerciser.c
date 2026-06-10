/*---------------------------------------------------------------------------*\

  rade_exerciser.c

  Minimal exerciser for the RADE V1/V2 co-existence public API. Demonstrates the
  two gates entirely through rade_api.h (no internal headers):

    Gate 1 (selection): open a V1 and a V2 handle in the same process, confirm
      rade_protocol() and every rade_n_*() helper return the correct per-protocol
      values, and that the two handles coexist independently.

    Gate 2 (E2E): drive a full V2 transmit->receive loop through the public API -
      read 36-float/frame features, rade_tx() per modem frame -> IQ, rade_tx_eoo(),
      then the rade_nin()/rade_rx() pull loop -> decoded 36-float/frame features.
      Writes features_out for an external loss/quality comparison vs tx2.py/rx2.py
      and for vocoder synthesis (lpcnet_demo -fargan-synthesis) to decoded.wav.

  Usage:
    rade_exerciser                         # Gate 1 only
    rade_exerciser <features_in.f32> <features_out.f32>   # Gate 1 + Gate 2

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "rade_api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NB_TOTAL_FEATURES 36

static int check(const char *name, int got, int want) {
    int ok = (got == want);
    printf("    %-24s = %-5d (expect %-5d) %s\n", name, got, want, ok ? "OK" : "FAIL");
    return ok;
}

static int gate1(void) {
    printf("== Gate 1: protocol selection + per-protocol sizes (same process) ==\n");
    struct rade *v1 = rade_open("", 0);
    struct rade *v2 = rade_open("", RADE_PROTOCOL_V2);
    if (!v1 || !v2) {
        printf("  rade_open failed (v1=%p v2=%p)\n", (void *)v1, (void *)v2);
        if (v1) rade_close(v1);
        if (v2) rade_close(v2);
        return 0;
    }
    int ok = 1;
    printf("  rade_version() = %d\n", rade_version());

    printf("  -- V1 handle (flags=0) --\n");
    ok &= check("V1 rade_protocol", rade_protocol(v1), 1);
    ok &= check("V1 n_features_in_out", rade_n_features_in_out(v1), 432);
    ok &= check("V1 n_tx_out", rade_n_tx_out(v1), 960);
    ok &= check("V1 n_tx_eoo_out", rade_n_tx_eoo_out(v1), 1152);
    ok &= check("V1 nin", rade_nin(v1), 960);
    ok &= check("V1 n_eoo_bits", rade_n_eoo_bits(v1), 180);

    printf("  -- V2 handle (flags=RADE_PROTOCOL_V2) --\n");
    ok &= check("V2 rade_protocol", rade_protocol(v2), 2);
    ok &= check("V2 n_features_in_out", rade_n_features_in_out(v2), 144);
    ok &= check("V2 n_tx_out", rade_n_tx_out(v2), 320);
    ok &= check("V2 n_tx_eoo_out", rade_n_tx_eoo_out(v2), 960);
    ok &= check("V2 nin", rade_nin(v2), 160);
    ok &= check("V2 n_eoo_bits", rade_n_eoo_bits(v2), 0);

    /* both handles still valid & distinct after interleaved use */
    ok &= (rade_protocol(v1) == 1 && rade_protocol(v2) == 2 && v1 != v2);

    rade_close(v1);
    rade_close(v2);
    printf("  Gate 1: %s\n\n", ok ? "PASS" : "FAIL");
    return ok;
}

static int gate2(const char *infile, const char *outfile) {
    printf("== Gate 2: V2 end-to-end through the public API ==\n");

    FILE *f = fopen(infile, "rb");
    if (!f) { printf("  cannot open %s\n", infile); return 0; }
    fseek(f, 0, SEEK_END); long nb = ftell(f); fseek(f, 0, SEEK_SET);
    int nframes_in = (int)(nb / 4) / NB_TOTAL_FEATURES;
    float *feat = (float *)malloc(sizeof(float) * (size_t)nframes_in * NB_TOTAL_FEATURES);
    if ((int)fread(feat, sizeof(float), (size_t)nframes_in * NB_TOTAL_FEATURES, f) != nframes_in * NB_TOTAL_FEATURES) {
        printf("  short read\n"); fclose(f); return 0;
    }
    fclose(f);

    struct rade *r = rade_open("", RADE_PROTOCOL_V2);
    if (!r) { printf("  rade_open(V2) failed\n"); return 0; }

    int nfin = rade_n_features_in_out(r);              /* 144 = 4 frames * 36 */
    int fpmf = nfin / NB_TOTAL_FEATURES;               /* 4 feature frames / modem frame */
    int ntx  = rade_n_tx_out(r);                       /* 320 */
    int neoo = rade_n_tx_eoo_out(r);                   /* 960 */
    int n_mf = nframes_in / fpmf;                      /* whole modem frames */
    int flush_mf = 10;                                 /* trailing silence to flush the rx */

    long iq_cap = (long)n_mf * ntx + neoo + (long)flush_mf * ntx;
    RADE_COMP *iq = (RADE_COMP *)malloc(sizeof(RADE_COMP) * (size_t)iq_cap);
    long iqn = 0;
    for (int mf = 0; mf < n_mf; mf++)
        iqn += rade_tx(r, &iq[iqn], &feat[(long)mf * nfin]);
    iqn += rade_tx_eoo(r, &iq[iqn]);
    for (long i = 0; i < (long)flush_mf * ntx; i++) { iq[iqn + i].real = 0.0f; iq[iqn + i].imag = 0.0f; }
    iqn += (long)flush_mf * ntx;

    /* RX pull loop */
    float *out = (float *)malloc(sizeof(float) * (size_t)(nframes_in + 256) * NB_TOTAL_FEATURES);
    long outn = 0, prx = 0;
    int decoded_frames = 0, eoo_events = 0, sync_seen = 0, best_snr = -100;
    float eoo_bits[256];
    while (prx + rade_nin(r) <= iqn) {
        int nin = rade_nin(r);
        int has_eoo = 0;
        int nfloats = rade_rx(r, &out[outn], &has_eoo, eoo_bits, &iq[prx]);
        prx += nin;
        if (nfloats > 0) { outn += nfloats; decoded_frames += nfloats / NB_TOTAL_FEATURES; }
        if (has_eoo) eoo_events++;
        if (rade_sync(r)) { sync_seen = 1; int snr = rade_snrdB_3k_est(r); if (snr > best_snr) best_snr = snr; }
    }

    FILE *fo = fopen(outfile, "wb");
    if (fo) { fwrite(out, sizeof(float), (size_t)outn, fo); fclose(fo); }

    printf("  input feature frames : %d  (%d modem frames)\n", nframes_in, n_mf);
    printf("  TX IQ samples        : %ld (data %d + eoo %d + flush %d)\n",
           iqn, n_mf * ntx, neoo, flush_mf * ntx);
    printf("  decoded feature frames: %d  -> %s (%ld floats)\n", decoded_frames, outfile, outn);
    printf("  reached sync         : %s\n", sync_seen ? "yes" : "no");
    printf("  EOO events           : %d\n", eoo_events);
    printf("  peak in-sync SNR (dB): %d\n", best_snr);

    rade_close(r);
    free(feat); free(iq); free(out);
    int ok = sync_seen && decoded_frames > 0;
    printf("  Gate 2: %s\n\n", ok ? "PASS (ran end-to-end)" : "FAIL");
    return ok;
}

int main(int argc, char **argv) {
    rade_initialize();
    int ok = gate1();
    if (argc >= 3) ok &= gate2(argv[1], argv[2]);
    else printf("(pass <features_in.f32> <features_out.f32> to also run Gate 2)\n");
    rade_finalize();
    return ok ? 0 : 1;
}
