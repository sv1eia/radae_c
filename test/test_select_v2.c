/*---------------------------------------------------------------------------*\

  test_select_v2.c

  Selection gate (ctest): open a V1 and a V2 handle in the same process
  through the public API and confirm rade_protocol() and every rade_n_*() helper
  return the correct per-protocol values, and that the two handles coexist.
  Self-contained (no data files).

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "rade_api.h"
#include <stdio.h>

static int chk(const char *n, int got, int want) {
    int ok = (got == want);
    printf("  %-22s = %-5d (expect %-5d) %s\n", n, got, want, ok ? "OK" : "FAIL");
    return ok;
}

int main(void) {
    rade_initialize();
    struct rade *v1 = rade_open("", 0);
    struct rade *v2 = rade_open("", RADE_PROTOCOL_V2);
    if (!v1 || !v2) { printf("rade_open failed (v1=%p v2=%p)\n", (void *)v1, (void *)v2); return 1; }

    int ok = 1;
    ok &= chk("V1 protocol",         rade_protocol(v1),          1);
    ok &= chk("V1 n_features_in_out", rade_n_features_in_out(v1), 432);
    ok &= chk("V1 n_tx_out",          rade_n_tx_out(v1),          960);
    ok &= chk("V1 n_tx_eoo_out",      rade_n_tx_eoo_out(v1),      1152);
    ok &= chk("V1 nin",               rade_nin(v1),               960);
    ok &= chk("V1 n_eoo_bits",        rade_n_eoo_bits(v1),        180);
    ok &= chk("V2 protocol",          rade_protocol(v2),          2);
    ok &= chk("V2 n_features_in_out", rade_n_features_in_out(v2), 144);
    ok &= chk("V2 n_tx_out",          rade_n_tx_out(v2),          320);
    ok &= chk("V2 n_tx_eoo_out",      rade_n_tx_eoo_out(v2),      960);
    ok &= chk("V2 nin",               rade_nin(v2),               160);
    ok &= chk("V2 n_eoo_bits",        rade_n_eoo_bits(v2),        0);

    /* both handles still valid and distinct */
    ok &= (rade_protocol(v1) == 1 && rade_protocol(v2) == 2 && v1 != v2);

    rade_close(v1);
    rade_close(v2);
    rade_finalize();
    printf("test_select_v2: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
