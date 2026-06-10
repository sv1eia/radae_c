#!/usr/bin/env python3
#
# Copyright (C) 2026 Christos Nikolaou (SV1EIA) <sv1eia@gmail.com>
# BSD-2-Clause (see LICENSE).
# Dump RADE V2 demodulator + EOO-detector parity vectors. Test-only tool.
#
#   RADAE_ROOT=/path/to/radae python3 dump_demod_v2.py <output_dir>
#
# Demod: clean TX modem frames -> model.receiver(run_decoder=False) -> z_hat.
#   demod_v2_rxi.f32  (NSTEPS*320 complex)  modem-frame IQ (demod input)
#   demod_v2_zhat.f32 (NSTEPS*56)           golden z_hat (model.receiver output)
# EOO: per-symbol channel-sparsity corr for EOO and data symbols.
#   eoo_v2_rxtd.f32   (N*M complex)         post-CP M-sample symbols
#   eoo_v2_corr.f32   (N)                   golden e_cp/e_total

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
              bottleneck=0, cyclic_prefix=0.004, w1_dec=W1_DEC, w1_dec_stateful=W1_DEC, peak=True,
              time_offset=-16, correct_time_offset=-8)
ck = torch.load(os.path.join(RADAE_ROOT, "250725/checkpoints/checkpoint_epoch_200.pth"),
                map_location='cpu', weights_only=True)
sd, md = ck['state_dict'], model.state_dict()
pre = {k: v for k, v in sd.items() if k in md and v.shape == md[k].shape}
md.update(pre)
model.load_state_dict(md, strict=False)
model.core_encoder_statefull_load_state_dict()
model.eval()

tx = RADEv2Transmitter(model)
M, Ncp, sym_len = model.M, model.Ncp, model.M + model.Ncp

# --- demod parity: clean frames -> z_hat ---
T = NSTEPS * model.enc_stride
feats36 = np.zeros((T, NB_TOTAL), dtype=np.float32)
s = 7
for t in range(T):
    for f in range(NB_TOTAL):
        s = (s * 1103515245 + 12345) & 0x7fffffff
        feats36[t, f] = ((s >> 8) % 2000) / 1000.0 - 1.0
feats21 = np.concatenate([feats36[:, :NUM_USED], -np.ones((T, 1), dtype=np.float32)], axis=1)

rxi_list, zhat_list = [], []
for i in range(0, T, model.enc_stride):
    frame = tx.transmit_frame(torch.tensor(feats21[i:i + model.enc_stride]).unsqueeze(0))  # (320,)
    rxi_list.append(frame.astype(np.complex64))
    zh = model.receiver(torch.tensor(frame, dtype=torch.complex64), run_decoder=False)
    zhat_list.append(zh.detach().numpy().flatten().astype(np.float32))
rxi = np.concatenate(rxi_list).astype(np.complex64)
zhat = np.concatenate(zhat_list).astype(np.float32)

# --- EOO corr parity (exact _detect_eoo formula) ---
pend = model.pend.numpy()


def eoo_corr(rx_sym_td):
    pend_fd = np.fft.fft(pend)
    rx_fd = np.fft.fft(rx_sym_td)
    active = np.abs(pend_fd) > np.max(np.abs(pend_fd)) * 1e-3
    H = np.zeros(M, dtype=np.complex64)
    H[active] = rx_fd[active] / pend_fd[active]
    h = np.fft.ifft(H)
    e_total = np.sum(np.abs(h) ** 2) + 1e-12
    e_cp = np.sum(np.abs(h[:Ncp]) ** 2) + np.sum(np.abs(h[-Ncp:]) ** 2)
    return float(e_cp / e_total)


eoo = model.eoo_v2.numpy().flatten()    # 6 * sym_len
rxtd_list, corr_list = [], []
for i in range(6):                       # EOO symbols
    td = eoo[i * sym_len:(i + 1) * sym_len][Ncp:].astype(np.complex64)
    rxtd_list.append(td); corr_list.append(eoo_corr(td))
for i in range(4):                       # data symbols (post-CP M samples)
    td = rxi[i * sym_len:(i + 1) * sym_len][Ncp:].astype(np.complex64)
    rxtd_list.append(td); corr_list.append(eoo_corr(td))
rxtd = np.concatenate(rxtd_list).astype(np.complex64)
corr = np.array(corr_list, dtype=np.float32)

outdir = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(outdir, exist_ok=True)
rxi.tofile(os.path.join(outdir, "demod_v2_rxi.f32"))
zhat.tofile(os.path.join(outdir, "demod_v2_zhat.f32"))
rxtd.tofile(os.path.join(outdir, "eoo_v2_rxtd.f32"))
corr.tofile(os.path.join(outdir, "eoo_v2_corr.f32"))
print(f"demod_v2: rxi {rxi.shape} zhat {zhat.shape} | eoo rxtd {rxtd.shape} "
      f"corr[min,max]=[{float(corr.min()):.3f},{float(corr.max()):.3f}]")
