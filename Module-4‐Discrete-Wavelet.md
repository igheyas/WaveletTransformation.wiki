📋 # Week 4: Discrete Wavelet Transform (DWT) Basics
📝 Outline
Goals

From CWT to DWT: Dyadic Sampling

Scaling & Wavelet Functions

Approximation & Detail Coefficients

Perfect Reconstruction Formula

Example: Haar Wavelet

Exercises

<img width="1328" height="600" alt="image" src="https://github.com/user-attachments/assets/e4bee6e6-637e-45d9-a2f7-ffe7837842ba" />

<img width="1318" height="548" alt="image" src="https://github.com/user-attachments/assets/ca2da292-d9e6-4999-812b-c277e951fe44" />
<img width="1430" height="516" alt="image" src="https://github.com/user-attachments/assets/5f4eb7a5-630c-442c-a4ff-cb7e407370a1" />
<img width="1342" height="948" alt="image" src="https://github.com/user-attachments/assets/669ef6d4-8c3a-4602-aad9-b2ab60f23bc1" />
<img width="1258" height="482" alt="image" src="https://github.com/user-attachments/assets/30040efd-281e-42a8-83d2-a52e5639762c" />
<img width="706" height="624" alt="image" src="https://github.com/user-attachments/assets/c08000cf-0c0d-4e60-86bd-65aa5a7299d6" />

```python
import pywt
cA, cD = pywt.dwt(f, 'haar')

```
<img width="720" height="270" alt="image" src="https://github.com/user-attachments/assets/5d24041a-67fb-447b-ad0a-d5ae246c5e0a" />

```python
f_rec = pywt.idwt(cA, cD, 'haar')

```
<img width="1476" height="888" alt="image" src="https://github.com/user-attachments/assets/c07f3d1e-fb13-4f17-baf8-988c0f225756" />

# Dyadic Sampling
<img width="1740" height="802" alt="image" src="https://github.com/user-attachments/assets/40179db5-9ded-4a2f-96d9-5494409a6911" />
<img width="1420" height="610" alt="image" src="https://github.com/user-attachments/assets/ea6b8899-9787-45d2-aa95-c0bbc53fb1a4" />
<img width="1280" height="440" alt="image" src="https://github.com/user-attachments/assets/7c9f1057-63a8-4882-8923-d3e64fb48fb4" />
<img width="1682" height="594" alt="image" src="https://github.com/user-attachments/assets/f59f2480-8221-40ed-abf7-5cc39d00d170" />

##### Here’s a quick snippet using PyWavelets to list all built-in discrete wavelets:

```python
import pywt

# 1. Simple list of all discrete wavelet names
discrete_wavs = pywt.wavelist(kind='discrete')
print("Available discrete wavelets:\n", discrete_wavs)

# 2. (Optional) Group them by family
print("\nWavelets by family:")
for fam in pywt.families():
    names = pywt.wavelist(family=fam, kind='discrete')
    print(f"  {fam:6s}: {names}")
```
## Output
<img width="2252" height="1116" alt="image" src="https://github.com/user-attachments/assets/3fb243db-e9b8-4559-ab4a-20de047de6ed" />

##### Below is a concise guide to the wavelet families you saw in your listing, with three parts:

1) Morlet is not a discrete wavelet
When you run

```python
pywt.wavelist(kind='discrete')

```
you only get orthogonal/biorthogonal (DWT) wavelets:
['haar', 'db1', …, 'db38', 'sym2', …, 'sym20', 'coif1', …, 'coif17', 'bior1.1', …, 'bior6.8', 'rbio1.1', …, 'rbio6.8', 'dmey']

Morlet ('morl') lives in the continuous list

```python
pywt.wavelist(kind='continuous')
# ['cgau1',…,'cgau8','fbsp','gaus1',…,'gaus8','mexh','morl','shan','cmor']

```
<img width="1644" height="506" alt="image" src="https://github.com/user-attachments/assets/11d3cf86-3384-4eea-950b-4622c42fad46" />
<img width="1750" height="670" alt="image" src="https://github.com/user-attachments/assets/f32f068e-07ba-48c8-882e-0de3b17cb578" />
<img width="1904" height="818" alt="image" src="https://github.com/user-attachments/assets/8ab1c026-9b2c-4c2a-8590-d48ff39e1761" />
<img width="1794" height="796" alt="image" src="https://github.com/user-attachments/assets/43435122-f6f7-45af-ae75-7b4d305bd8ad" />
<img width="1648" height="480" alt="image" src="https://github.com/user-attachments/assets/e7cb3c6f-352e-457b-adf5-8b8c0af25072" />
---

```python
# dwt_energy_reconstruction.py

import numpy as np
import matplotlib.pyplot as plt
import pywt
from scipy.signal import chirp

# 1) Create a non-stationary signal: two chirps + noise
fs = 1000                     # sampling rate (Hz)
T  = 1.0                      # duration (s)
t  = np.linspace(0, T, int(fs*T), endpoint=False)

signal = np.zeros_like(t)
half = len(t)//2
# up-chirp  50→200 Hz over first half
signal[:half] = chirp(t[:half], f0=50,  f1=200, t1=T/2, method='linear')
# down-chirp 200→50 Hz over second half
signal[half:] = chirp(t[half:], f0=200, f1=50,  t1=T/2, method='linear')
# add white noise
signal += 0.2 * np.random.randn(len(t))

# 2) Estimate time-domain energy
E_time = np.sum(signal**2)
print(f"Time-domain energy: {E_time:.6f}")

# 3) Discrete Wavelet Transform (multi-level)
wavelet = 'db4'
max_level = pywt.dwt_max_level(len(signal), pywt.Wavelet(wavelet).dec_len)
level = min(4, max_level)     # choose e.g. 4 levels (<= max_level)

coeffs = pywt.wavedec(signal, wavelet, level=level)
cA, cDs = coeffs[0], coeffs[1:]  # cA = approximation @ level, cDs = list of detail arrays

# 4) Estimate wavelet-domain energy (sum of squares of all coeffs)
E_wav = np.sum(cA**2) + sum(np.sum(d**2) for d in cDs)
print(f"Wavelet-domain energy: {E_wav:.6f}")

# energies should match (up to numerical rounding)
print(f"Energy mismatch: {E_wav - E_time:.6e}")

# 5) Reconstruct signal from the coefficients
signal_rec = pywt.waverec(coeffs, wavelet)
# waverec may return array slightly longer due to padding → truncate
signal_rec = signal_rec[:len(signal)]

# 6) Reconstruction performance metrics
mse = np.mean((signal - signal_rec)**2)
snr = 10 * np.log10(np.sum(signal**2) / np.sum((signal - signal_rec)**2))
print(f"Reconstruction MSE: {mse:.6e}")
print(f"Reconstruction SNR: {snr:.2f} dB")

# 7) Optional: plot original vs reconstructed
plt.figure(figsize=(10, 3))
plt.plot(t, signal,     label='Original',    alpha=0.7)
plt.plot(t, signal_rec, label='Reconstructed',alpha=0.7)
plt.xlabel('Time [s]')
plt.ylabel('Amplitude')
plt.title(f'DWT Reconstruction (wavelet={wavelet}, levels={level})')
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()

```
## Output
<img width="2124" height="776" alt="image" src="https://github.com/user-attachments/assets/a0f04600-4fef-4f52-8b9a-2b38bacba3d6" />
<img width="1736" height="768" alt="image" src="https://github.com/user-attachments/assets/8a566423-4522-4a95-ae4e-e9263fbd0d72" />

---
<img width="1670" height="734" alt="image" src="https://github.com/user-attachments/assets/b74b2479-7314-4f2d-9653-fe0ca8d8ff37" />

```python
import numpy as np
import pywt

# ... (steps 1&2: generate `signal` and compute E_time as before) ...

wavelet   = 'db4'
max_level = pywt.dwt_max_level(len(signal), pywt.Wavelet(wavelet).dec_len)
level     = min(4, max_level)

# 3) DWT in periodization mode
coeffs = pywt.wavedec(
    signal,
    wavelet,
    mode='periodization',    # <— important for perfect energy preservation
    level=level
)
# coeffs = [cA_level, cD_level, ..., cD1]

# 4) Wavelet-domain energy
E_wav = sum(np.sum(c**2) for c in coeffs)
print(f"Time-domain energy:   {E_time:.12f}")
print(f"Wavelet-domain energy: {E_wav:.12f}")
print(f"Energy mismatch:      {E_wav - E_time:.2e}")

# 5) Reconstruction (also periodization)
signal_rec = pywt.waverec(
    coeffs,
    wavelet,
    mode='periodization'
)[:len(signal)]

# now proceed with MSE/SNR etc.
mse = np.mean((signal - signal_rec)**2)
snr = 10*np.log10(np.sum(signal**2)/np.sum((signal-signal_rec)**2))
print(f"Reconstruction MSE: {mse:.2e}")
print(f"Reconstruction SNR: {snr:.2f} dB")

```
<img width="690" height="222" alt="image" src="https://github.com/user-attachments/assets/383cd3c6-94f4-43fb-a9bb-42beb7322519" />

<img width="1594" height="374" alt="image" src="https://github.com/user-attachments/assets/0a94e36b-d416-427d-bf06-a940d7db1c59" />

# total number of coefficients

```python
import pywt
import numpy as np

# --- assume you already have `signal` defined, e.g.: ---
# fs = 1000
# T  = 1.0
# t  = np.linspace(0, T, int(fs*T), endpoint=False)
# signal = np.sin(2*np.pi*50*t)  # example signal

# 1) Perform a multilevel DWT
wavelet = 'db4'
max_level = pywt.dwt_max_level(len(signal), pywt.Wavelet(wavelet).dec_len)
level = min(4, max_level)
coeffs = pywt.wavedec(signal, wavelet, mode='periodization', level=level)

# 2) Print how many coefficient arrays we got
print(f"Number of coefficient arrays (approx + details): {len(coeffs)}\n")

# 3) Print the shape (size) of each array
# coeffs[0] = approximation at the last level
# coeffs[1:] = detail coefficients from last->first level
print(f"Approximation  cA (level {level}) shape: {coeffs[0].shape}")
for j, cD in enumerate(coeffs[1:], start=1):
    print(f"Detail coeffs d{level-j+1} (level {level-j+1}) shape: {cD.shape}")

# If you also want the total number of coefficients:
total_coeffs = sum(c.size for c in coeffs)
print(f"\nTotal number of DWT coefficients: {total_coeffs}")

```
### Output
<img width="888" height="334" alt="image" src="https://github.com/user-attachments/assets/30dab75a-5d55-46d5-8d0f-cf976c8656f1" />


# Orthogonal vs. Biorthogonal Wavelets
<img width="1588" height="304" alt="image" src="https://github.com/user-attachments/assets/981a4eca-08eb-4400-9fa7-a176d822266b" />
<img width="1446" height="982" alt="image" src="https://github.com/user-attachments/assets/db815956-5749-4036-ae00-59be0d30fe2b" />
<img width="1630" height="836" alt="image" src="https://github.com/user-attachments/assets/a1cdb832-b83c-4919-a2e0-197aa0347a2f" /> 
<img width="1402" height="812" alt="image" src="https://github.com/user-attachments/assets/9e52aed5-3b5d-461d-b08b-b6ceb6a581ed" />
<img width="1692" height="784" alt="image" src="https://github.com/user-attachments/assets/2a3c4776-06c1-44c5-ac31-4d4da36a51b0" />

[Future Works](Future Work)
