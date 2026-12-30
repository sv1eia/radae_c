/*---------------------------------------------------------------------------*\

  test_data_symbol_v2.c

  End-to-end gate (ctest) for the RADE V2 BPSK auxiliary data-symbol channel.
  Encodes a test string as a cycling stream of +/-1 BPSK symbols (one per modem
  frame) via rade_tx_set_data_symbol(), runs the IQ through the V2 receiver with
  no added noise, collects one soft-decision symbol per decoded frame with
  rade_rx_get_data_symbol(), and recovers the string with a sliding-window
  search (which absorbs the acquisition latency). No vocoder input, no data
  files. Proves the aux channel carries a bit per frame and the Rx soft-decision
  sign/scale are correct. Modelled on the reference rade_v2_text_test.

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
  BSD-2-Clause (see LICENSE).
*/

#include "rade_api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_MSG      "hello world"
#define N_TX_FRAMES   300   /* modem frames to send: acquisition + several message copies */
#define SKIP_SYMBOLS  60    /* discard symbols during the acquisition window */

int main(void) {
    rade_initialize();
    struct rade *r = rade_open("", RADE_PROTOCOL_V2);
    if (!r) { printf("rade_open(V2) failed\n"); return 1; }

    int n_features = rade_n_features_in_out(r);   /* 144 = 4 frames * 36 */
    int n_tx_out   = rade_n_tx_out(r);            /* 320 */
    int n_eoo_out  = rade_n_tx_eoo_out(r);        /* 960 */
    int nin_max    = rade_nin_max(r);

    /* Cycling bit stream from TEST_MSG: MSB first, +1.0 = 1, -1.0 = 0. */
    int msg_len = (int)strlen(TEST_MSG);
    int n_bits  = msg_len * 8;
    float *tx_bits = (float *)malloc(sizeof(float) * (size_t)n_bits);
    for (int i = 0; i < msg_len; i++) {
        unsigned char c = (unsigned char)TEST_MSG[i];
        for (int b = 0; b < 8; b++)
            tx_bits[i * 8 + b] = ((c >> (7 - b)) & 1) ? 1.0f : -1.0f;
    }

    /* TX: silence features, one data symbol per modem frame, then the EOO. */
    long       tx_cap      = (long)N_TX_FRAMES * n_tx_out + n_eoo_out;
    RADE_COMP *tx_buf      = (RADE_COMP *)malloc(sizeof(RADE_COMP) * (size_t)tx_cap);
    float     *features_in = (float *)calloc((size_t)n_features, sizeof(float));
    if (!tx_bits || !tx_buf || !features_in) { printf("alloc failed\n"); return 1; }

    long tx_pos = 0;
    for (int frame = 0; frame < N_TX_FRAMES; frame++) {
        rade_tx_set_data_symbol(r, tx_bits[frame % n_bits]);
        tx_pos += rade_tx(r, &tx_buf[tx_pos], features_in);
    }
    tx_pos += rade_tx_eoo(r, &tx_buf[tx_pos]);

    /* RX: one soft-decision symbol per decoded frame. */
    float     *features_out = (float *)malloc(sizeof(float) * (size_t)n_features);
    RADE_COMP *rx_in        = (RADE_COMP *)malloc(sizeof(RADE_COMP) * (size_t)nin_max);
    float     *rx_symbols   = (float *)malloc(sizeof(float) * (size_t)(N_TX_FRAMES + 100));
    if (!features_out || !rx_in || !rx_symbols) { printf("alloc failed\n"); return 1; }

    int  n_rx_symbols = 0, has_eoo = 0;
    long rx_pos = 0;
    while (rx_pos + rade_nin(r) <= tx_pos) {
        int nin = rade_nin(r);
        memcpy(rx_in, &tx_buf[rx_pos], sizeof(RADE_COMP) * (size_t)nin);
        rx_pos += nin;
        int n_out = rade_rx(r, features_out, &has_eoo, NULL, rx_in);
        if (n_out > 0)
            rx_symbols[n_rx_symbols++] = rade_rx_get_data_symbol(r);
    }
    printf("data_symbol_v2: %d symbols received\n", n_rx_symbols);

    /* Sliding-window search for TEST_MSG after the acquisition window. */
    int found = 0, found_off = 0;
    for (int start = SKIP_SYMBOLS; start <= n_rx_symbols - n_bits && !found; start++) {
        char decoded[sizeof(TEST_MSG)] = {0};
        int printable = 1;
        for (int i = 0; i < msg_len && printable; i++) {
            unsigned char c = 0;
            for (int b = 0; b < 8; b++)
                if (rx_symbols[start + i * 8 + b] > 0.0f)
                    c |= (unsigned char)(1 << (7 - b));
            decoded[i] = (char)c;
            if (c < 32 || c > 126) printable = 0;
        }
        if (printable && memcmp(decoded, TEST_MSG, (size_t)msg_len) == 0) {
            found = 1; found_off = start;
        }
    }
    if (found) printf("  found '%s' at symbol offset %d\n", TEST_MSG, found_off);
    else       printf("  '%s' not found in %d symbols (after skip %d)\n",
                      TEST_MSG, n_rx_symbols, SKIP_SYMBOLS);

    printf("test_data_symbol_v2: %s\n", found ? "PASS" : "FAIL");

    free(tx_bits); free(tx_buf); free(features_in);
    free(features_out); free(rx_in); free(rx_symbols);
    rade_close(r);
    rade_finalize();
    return found ? 0 : 1;
}
