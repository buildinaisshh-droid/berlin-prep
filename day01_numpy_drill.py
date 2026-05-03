"""
day01_numpy_drill.py
--------------------
Covers: array slicing, broadcasting, vectorized ops vs loops (benchmarked).
Domain: synthetic EEG-like data (channels x time) so operations are meaningful.
"""

import numpy as np
import time

rng = np.random.default_rng(42)

N_CHANNELS = 64
N_SAMPLES  = 10_000
N_EPOCHS   = 200

data = rng.standard_normal((N_CHANNELS, N_SAMPLES))

print("=" * 60)
print("NUMPY DRILL — EEG-flavored arrays")
print("=" * 60)

print("\n── 1. SLICING ──")
frontal = data[:8, :]
print(f"Frontal channels:      {frontal.shape}")
window = data[:, 2000:3000]
print(f"1s window:             {window.shape}")
decimated = data[::2, -500:]
print(f"Decimated + tail:      {decimated.shape}")
ch0_flipped = data[0, ::-1]
print(f"Ch0 time-reversed:     {ch0_flipped.shape}")

print("\n── 2. BROADCASTING ──")
chan_mean = data.mean(axis=1, keepdims=True)
chan_std  = data.std(axis=1,  keepdims=True)
z_scored  = (data - chan_mean) / chan_std
print(f"Z-scored shape:        {z_scored.shape}")
print(f"Ch0 mean after z:      {z_scored[0].mean():.6f}  (should be ~0)")
print(f"Ch0 std  after z:      {z_scored[0].std():.6f}  (should be ~1)")
gains = rng.uniform(0.8, 1.2, size=(N_CHANNELS, 1))
corrected = z_scored * gains
print(f"Gain-corrected shape:  {corrected.shape}")
rms     = np.sqrt((data ** 2).mean(axis=1))
t_env   = np.abs(np.sin(np.linspace(0, 2*np.pi, N_SAMPLES)))
product = rms[:, np.newaxis] * t_env[np.newaxis, :]
print(f"Outer product shape:   {product.shape}")

print("\n── 3. BENCHMARK: vectorized vs loop ──")

def rms_loop(arr):
    result = np.empty(arr.shape[0])
    for i in range(arr.shape[0]):
        result[i] = np.sqrt(np.mean(arr[i] ** 2))
    return result

def rms_vec(arr):
    return np.sqrt((arr ** 2).mean(axis=1))

N_REPS = 500
t0 = time.perf_counter()
for _ in range(N_REPS):
    rms_loop(data)
loop_ms = (time.perf_counter() - t0) / N_REPS * 1000

t0 = time.perf_counter()
for _ in range(N_REPS):
    rms_vec(data)
vec_ms = (time.perf_counter() - t0) / N_REPS * 1000

print(f"Loop time:             {loop_ms:.4f} ms")
print(f"Vectorized time:       {vec_ms:.4f} ms")
print(f"Speedup:               {loop_ms / vec_ms:.1f}x")

epochs = rng.standard_normal((N_EPOCHS, N_CHANNELS, 500))

def epoch_var_loop(arr):
    out = np.empty((arr.shape[0], arr.shape[1]))
    for ep in range(arr.shape[0]):
        for ch in range(arr.shape[1]):
            out[ep, ch] = arr[ep, ch].var()
    return out

def epoch_var_vec(arr):
    return arr.var(axis=2)

t0 = time.perf_counter()
for _ in range(50):
    epoch_var_loop(epochs)
loop2_ms = (time.perf_counter() - t0) / 50 * 1000

t0 = time.perf_counter()
for _ in range(50):
    epoch_var_vec(epochs)
vec2_ms = (time.perf_counter() - t0) / 50 * 1000

print(f"\nEpoch variance (200x64x500):")
print(f"Loop time:             {loop2_ms:.4f} ms")
print(f"Vectorized time:       {vec2_ms:.4f} ms")
print(f"Speedup:               {loop2_ms / vec2_ms:.1f}x")

print("\ndone.")

