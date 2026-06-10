#!/usr/bin/env python3
#
# Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
# BSD-2-Clause (see LICENSE).
# Dump RADE V2 transmitter parity vectors using RADEv2Transmitter exactly as
# tx2.py drives it. Deterministic 36-float features -> (first 20 + aux=-1) ->
# stateful encoder -> OFDM modulator -> IQ; plus the EOO frame. Test-only tool.
#
#   RADAE_ROOT=/path/to/radae python3 dump_tx_v2.py <output_dir>
#
# Writes (float32):
#   tx_v2_feats.f32 (NSTEPS*4*36)   36-float input features (C TX reformats 36->21)
#   tx_v2_z.f32     (NSTEPS*56)     per-frame latents (modulator-isolation input)
#   tx_v2_iq.f32    (NSTEPS*320)    modulated IQ (complex64)
#   tx_v2_eoo.f32   (960)           EOO frame IQ (complex64)

import os
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ""
RADAE_ROOT = os.environ.get("RADAE_ROOT", "/mnt/i/FreeDV/radae")
sys.path.insert(0, RADAE_ROOT)

import numpy as np
import torch
from radae import RADAE                 # noqa: E402
from radae_v2 import RADEv2Transmitter  # noqa: E402

NUM_FEATURES = 21
LATENT_DIM = 56
W1_DEC = 128
NSTEPS = 8
NB_TOTAL = 36
NUM_USED = 20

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

tx = RADEv2Transmitter(model)

T = NSTEPS * model.enc_stride
feats36 = np.zeros((T, NB_TOTAL), dtype=np.float32)
s = 7
for t in range(T):
    for f in range(NB_TOTAL):
        s = (s * 1103515245 + 12345) & 0x7fffffff
        feats36[t, f] = ((s >> 8) % 2000) / 1000.0 - 1.0

# As tx2.py: first 20 features + aux=-1 -> 21
feats21 = np.concatenate([feats36[:, :NUM_USED], -np.ones((T, 1), dtype=np.float32)], axis=1)

iq_list, z_list = [], []
for i in range(0, T, model.enc_stride):
    fi = torch.tensor(feats21[i:i + model.enc_stride]).unsqueeze(0)   # (1, 4, 21)
    iq_list.append(tx.transmit_frame(fi))                            # (320,) complex64
    z_list.append(tx.last_z.numpy().flatten())                      # (56,)

iq = np.concatenate(iq_list).astype(np.complex64)
z = np.concatenate(z_list).astype(np.float32)
eoo = tx.eoo().astype(np.complex64)

outdir = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(outdir, exist_ok=True)
feats36.astype(np.float32).flatten().tofile(os.path.join(outdir, "tx_v2_feats.f32"))
z.tofile(os.path.join(outdir, "tx_v2_z.f32"))
iq.tofile(os.path.join(outdir, "tx_v2_iq.f32"))
eoo.tofile(os.path.join(outdir, "tx_v2_eoo.f32"))
print(f"tx_v2: feats {feats36.shape} z {z.shape} iq {iq.shape} eoo {eoo.shape} "
      f"iq_rms={float(np.sqrt((np.abs(iq)**2).mean())):.4f} eoo_peak={float(np.abs(eoo).max()):.4f}")
