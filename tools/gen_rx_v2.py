#!/usr/bin/env python3
#
# Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
# BSD-2-Clause (see LICENSE).
# Generate a RADE V2 receive signal (rx_v2.f32) for acquisition/receiver parity
# tests: deterministic features -> V2 transmitter -> concatenated IQ (data only,
# no EOO, no channel). Whole number of modem frames. Test-only tool.
#
#   RADAE_ROOT=/path/to/radae python3 gen_rx_v2.py <output_file> [n_modem_frames]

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
NB_TOTAL = 36
NUM_USED = 20

outfile = sys.argv[1] if len(sys.argv) > 1 else "rx_v2.f32"
n_modem = int(sys.argv[2]) if len(sys.argv) > 2 else 40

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

T = n_modem * model.enc_stride
feats36 = np.zeros((T, NB_TOTAL), dtype=np.float32)
s = 7
for t in range(T):
    for f in range(NB_TOTAL):
        s = (s * 1103515245 + 12345) & 0x7fffffff
        feats36[t, f] = ((s >> 8) % 2000) / 1000.0 - 1.0
feats21 = np.concatenate([feats36[:, :NUM_USED], -np.ones((T, 1), dtype=np.float32)], axis=1)

iq_list = []
for i in range(0, T, model.enc_stride):
    fi = torch.tensor(feats21[i:i + model.enc_stride]).unsqueeze(0)
    iq_list.append(tx.transmit_frame(fi))
iq = np.concatenate(iq_list).astype(np.complex64)

iq.tofile(outfile)
print(f"gen_rx_v2: {n_modem} modem frames, {len(iq)} samples -> {outfile} "
      f"rms={float(np.sqrt((np.abs(iq)**2).mean())):.4f}")
