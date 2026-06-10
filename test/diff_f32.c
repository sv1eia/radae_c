/*---------------------------------------------------------------------------*\

  diff_f32.c

  Compare two float32 binary files element-wise (parity harness for golden
  vectors dumped from the Python reference). Prints max/RMS error and exits
  non-zero if max error exceeds the tolerance.

  Usage: diff_f32 a.f32 b.f32 [tolerance]

  C port of radae/diff_f32.py.

\*---------------------------------------------------------------------------*/

/*
  Copyright (C) 2024 David Rowe
  BSD-2-Clause (see LICENSE).
*/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static long load(const char *path, float **out) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long bytes = ftell(f); fseek(f, 0, SEEK_SET);
    long n = bytes / (long)sizeof(float);
    float *buf = (float *)malloc((size_t)bytes);
    if (n > 0 && fread(buf, sizeof(float), (size_t)n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", path); exit(2); }
    fclose(f);
    *out = buf;
    return n;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: diff_f32 a.f32 b.f32 [tol]\n"); return 2; }
    double tol = (argc > 3) ? atof(argv[3]) : 1e-5;

    float *a, *b;
    long na = load(argv[1], &a), nb = load(argv[2], &b);
    if (na != nb) { fprintf(stderr, "length mismatch: %ld vs %ld\n", na, nb); return 2; }

    double max_err = 0.0, sum2 = 0.0;
    for (long i = 0; i < na; i++) {
        double e = fabs((double)a[i] - (double)b[i]);
        if (e > max_err) max_err = e;
        sum2 += e * e;
    }
    double rms = (na > 0) ? sqrt(sum2 / (double)na) : 0.0;
    printf("n=%ld max_err=%.6e rms=%.6e tol=%.6e -> %s\n",
           na, max_err, rms, tol, (max_err <= tol) ? "PASS" : "FAIL");
    free(a); free(b);
    return (max_err <= tol) ? 0 : 1;
}
