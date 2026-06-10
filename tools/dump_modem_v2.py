#!/usr/bin/env python3
#
# Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
# BSD-2-Clause (see LICENSE).
# Dump the RADE V2 OFDM modem setup arrays from the Python reference for C parity
# testing (radc_modem_v2 / test_modem_v2). Build-time / test-only tool.
#
#   RADAE_ROOT=/path/to/radae python3 dump_modem_v2.py <output_dir>
#
# Complex arrays are written as numpy complex64 (interleaved re,im float32);
# real arrays as float32. Matches radc_cf layout in radc_types.h.

import os
import sys
import numpy as np
import torch

RADAE_ROOT = os.environ.get("RADAE_ROOT", "/mnt/i/FreeDV/radae")
sys.path.insert(0, RADAE_ROOT)

from radae import RADAE  # noqa: E402

outdir = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(outdir, exist_ok=True)

# Same construction as tools/export_rade_v2_weights.py (V2 config).
model = RADAE(21, 56, EbNodB=100, Nzmf=1, rate_Fs=True, cyclic_prefix=0.004,
              w1_dec=128, w1_dec_stateful=128, peak=True)


def dump(name, t):
    a = t.detach().cpu().numpy()
    a = a.astype(np.complex64) if np.iscomplexobj(a) else a.astype(np.float32)
    a.tofile(os.path.join(outdir, name + ".f32"))
    print(f"  {name:10s} {str(a.shape):12s} {a.dtype}")


print(f"RADAE_ROOT={RADAE_ROOT}  outdir={outdir}")
dump("w",       model.w)
dump("Winv",    model.Winv)
dump("Wfwd",    model.Wfwd)
# NOTE: freq-domain P/Pend use distinct names (not just case) because the repo
# lives on a case-insensitive filesystem (Windows/DrvFs): "P.f32" and "p.f32"
# would collide.
dump("P_freq",    model.P)
dump("Pend_freq", model.Pend)
dump("p",         model.p)
dump("pend",      model.pend)
dump("p_cp",    model.p_cp)
dump("pend_cp", model.pend_cp)
dump("eoo_v2",  model.eoo_v2)
print("done")
