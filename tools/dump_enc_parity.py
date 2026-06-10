import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ""
sys.path.insert(0, '/mnt/i/FreeDV/radae')
import numpy as np, torch
import radae.radae_base as rb
rb.n = lambda x: x                      # disable simulated quantization noise (A.4)
from radae import RADAE

num_features = 21
m = RADAE(num_features, 80, EbNodB=100, rate_Fs=True, pilots=True, pilot_eq=True,
          eq_mean6=False, cyclic_prefix=0.004, coarse_mag=True, time_offset=-16, bottleneck=3)
ck = torch.load('/mnt/i/FreeDV/radae/model19_check3/checkpoints/checkpoint_epoch_100.pth',
                map_location='cpu')
m.load_state_dict(ck['state_dict'], strict=False)
m.core_encoder_statefull_load_state_dict()
m.eval()

T = 3 * 4                                # Nzmf * frames_per_step
feats = np.zeros((1, T, num_features), dtype=np.float32)
s = 7
for t in range(T):
    for f in range(num_features):
        s = (s * 1103515245 + 12345) & 0x7fffffff
        feats[0, t, f] = ((s >> 8) % 2000) / 1000.0 - 1.0
    feats[0, t, 20] = -1.0               # aux symbol, as the TX injects

with torch.inference_mode():
    z = m.core_encoder_statefull(torch.from_numpy(feats)).cpu().numpy().astype(np.float32)

feats.flatten().tofile('/tmp/parity_feats.f32')   # 252 floats (12*21)
z.flatten().tofile('/tmp/parity_z.f32')           # 240 floats (3*80)
print("python z: shape", z.shape, "rms", float(np.sqrt((z**2).mean())))
