#!/usr/bin/env python3
#
# Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
# BSD-2-Clause (see LICENSE).
# Dump RADE V2 encoder parity vectors: deterministic feature input + the golden
# latent z from the Python stateful V2 encoder (with the simulated quantization
# noise n() disabled, so the C forward pass can match closely). Test-only tool.
#
#   RADAE_ROOT=/path/to/radae python3 dump_enc_v2_parity.py <output_dir>
#
# Writes (float32):  enc_v2_feats.f32 (NSTEPS*4*21)   enc_v2_z.f32 (NSTEPS*56)

import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ""
RADAE_ROOT = os.environ.get("RADAE_ROOT", "/mnt/i/FreeDV/radae")
sys.path.insert(0, RADAE_ROOT)

import numpy as np
import torch
import radae.radae_base as rb
rb.n = lambda x: x                      # disable simulated quantization noise (A.4)
from radae import RADAE  # noqa: E402

NUM_FEATURES = 21
LATENT_DIM = 56
W1_DEC = 128
NSTEPS = 8                              # latent vectors (each from frames_per_step=4 frames)

# V2 model, loaded exactly as stateful_encoder_v2.py / export_rade_v2_weights.py.
model = RADAE(NUM_FEATURES, LATENT_DIM, EbNodB=100, Nzmf=1, rate_Fs=True,
              bottleneck=0, cyclic_prefix=0.004, w1_dec=W1_DEC, w1_dec_stateful=W1_DEC, peak=True)
ck = torch.load(os.path.join(RADAE_ROOT, "250725/checkpoints/checkpoint_epoch_200.pth"),
                map_location='cpu', weights_only=True)
sd, md = ck['state_dict'], model.state_dict()
pre = {k: v for k, v in sd.items() if k in md and v.shape == md[k].shape}
md.update(pre)
model.load_state_dict(md, strict=False)
model.core_encoder_statefull_load_state_dict()
model.eval()

T = NSTEPS * model.enc_stride
feats = np.zeros((1, T, NUM_FEATURES), dtype=np.float32)
s = 7                                    # deterministic LCG pseudo-random features
for t in range(T):
    for f in range(NUM_FEATURES):
        s = (s * 1103515245 + 12345) & 0x7fffffff
        feats[0, t, f] = ((s >> 8) % 2000) / 1000.0 - 1.0
    feats[0, t, 20] = -1.0               # aux symbol, as the TX injects

with torch.inference_mode():
    z = model.core_encoder_statefull(torch.from_numpy(feats)).cpu().numpy().astype(np.float32)

outdir = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(outdir, exist_ok=True)
feats.flatten().tofile(os.path.join(outdir, "enc_v2_feats.f32"))
z.flatten().tofile(os.path.join(outdir, "enc_v2_z.f32"))
print(f"enc_v2 parity: feats {feats.shape} z {z.shape} z_rms={float(np.sqrt((z**2).mean())):.4f}")
