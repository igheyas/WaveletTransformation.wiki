📋 Week 3: Properties of the Continuous Wavelet Transform
📝 Outline
Goals

Inversion (Reconstruction) Formula

Energy Conservation (Parseval’s Theorem for CWT)

Scalogram Interpretation

Worked Example

Exercises

<img width="1228" height="412" alt="image" src="https://github.com/user-attachments/assets/d7bfe7e0-8a8e-4fca-a0f1-9fe0455183cd" />
<img width="1542" height="876" alt="image" src="https://github.com/user-attachments/assets/fe988e29-9284-45f0-abe5-f5de8d135d91" />
<img width="1632" height="606" alt="image" src="https://github.com/user-attachments/assets/0a60c3bf-b6c4-481b-b56a-6fc044a10626" />
<img width="1886" height="836" alt="image" src="https://github.com/user-attachments/assets/90b4931e-fd8a-488d-9827-3de968662a6b" />
<img width="1726" height="1024" alt="image" src="https://github.com/user-attachments/assets/a696b2eb-82f8-437d-9c49-63a3b788fb1d" />

# Energy Estimation
<img width="1610" height="914" alt="image" src="https://github.com/user-attachments/assets/7b026c10-5c30-408a-80bf-7f1e7dc249b2" />
<img width="1686" height="820" alt="image" src="https://github.com/user-attachments/assets/c2b59e29-a81a-475e-a964-9abb45a705dc" />
<img width="1916" height="944" alt="image" src="https://github.com/user-attachments/assets/8a17f046-fce0-46a3-81f0-6151b661ae3f" />

# Energy of Continuous Wavelet

<img width="1686" height="594" alt="image" src="https://github.com/user-attachments/assets/7cf06332-f3b8-4701-86b4-d095c2c6b552" />
<img width="1714" height="606" alt="image" src="https://github.com/user-attachments/assets/461b3c41-f17f-4ac2-b806-86c03e95db47" />
<img width="1802" height="940" alt="image" src="https://github.com/user-attachments/assets/fa662d73-e643-4a84-b961-5dc6a7e0b06c" />
<img width="1804" height="708" alt="image" src="https://github.com/user-attachments/assets/e6244bf6-0976-49d4-8dbd-d4cf5370e92f" />
<img width="1590" height="380" alt="image" src="https://github.com/user-attachments/assets/87fd5230-0118-4e17-b9e5-d9ac69bf2670" />
<img width="1554" height="828" alt="image" src="https://github.com/user-attachments/assets/9890c26f-c3c6-4fee-8b98-1047bc34aeff" />
<img width="1556" height="498" alt="image" src="https://github.com/user-attachments/assets/67252ed4-8cca-4c96-94f2-4d6514aaf9d8" />
<img width="1142" height="384" alt="image" src="https://github.com/user-attachments/assets/9bc45ba7-e5d4-4c8b-9738-6128456ddcf9" />
<img width="1724" height="722" alt="image" src="https://github.com/user-attachments/assets/5167a34c-d431-4208-87a0-97fb4a8fffe3" />
<img width="1550" height="592" alt="image" src="https://github.com/user-attachments/assets/021d30c6-7b83-4e84-84aa-cc333f7e9c70" />
<img width="1446" height="386" alt="image" src="https://github.com/user-attachments/assets/b0dc48cb-118a-46c6-85d8-b060b69a3e64" />
<img width="1650" height="740" alt="image" src="https://github.com/user-attachments/assets/9c1b0c88-c545-4987-8d55-12f82b50b488" />
<img width="1382" height="728" alt="image" src="https://github.com/user-attachments/assets/0a695935-79bb-4769-ad74-85c6fb6a6098" />
<img width="1710" height="482" alt="image" src="https://github.com/user-attachments/assets/ac05da3c-76bb-4a66-9ae3-6d3f2bb22000" />

# Scalogram Vs Spectrogram
<img width="1598" height="630" alt="image" src="https://github.com/user-attachments/assets/53a2d375-acef-4bb4-a594-747b8711cfb6" />
<img width="1658" height="1088" alt="image" src="https://github.com/user-attachments/assets/20021278-ec6f-4a5e-aa13-8e9c340d3287" />

# Key takeaway
- Scalogram ≠ Spectrogram, though both show when and at what “frequency-like” band energy occurs.

- Scalograms use wavelets to give a zoomed-in view at high frequencies (good time detail) and a zoomed-out view at low frequencies (good frequency detail).

- Spectrograms slice the signal into equal-length windows, giving constant resolution everywhere.

---
Here’s a self‐contained script that you can drop into your venv (with PyWavelets ≥ 1.1.0) and run end-to-end. It will:
<img width="964" height="656" alt="image" src="https://github.com/user-attachments/assets/b41c5407-e7e5-4a7f-8536-5a8587170c32" />

```python
# continuous_wavelet_analysis.py

import numpy as np
import matplotlib.pyplot as plt
import pywt
from scipy.signal import chirp
from scipy.interpolate import interp1d

# 1. Generate a non-stationary signal: two chirps + noise
fs = 1000            # Hz
T  = 1.0             # seconds
t  = np.linspace(0, T, int(fs*T), endpoint=False)

signal = np.zeros_like(t)
#  up-chirp from 50→200 Hz
signal[:fs//2] = chirp(t[:fs//2], f0=50,  f1=200, t1=T/2, method='linear')
# down-chirp from 300→100 Hz
signal[fs//2:] = chirp(t[fs//2:], f0=300, f1=100, t1=T/2, method='linear')
# add white noise
signal += 0.2 * np.random.randn(len(t))

# 2. Time-domain energy
E_time = np.trapz(np.abs(signal)**2, t)
print(f"Time-domain energy: {E_time:.6f}")

# 3. Continuous wavelet transform
wavelet = 'morl'
scales  = np.arange(1, 128)
coefs, freqs = pywt.cwt(signal, scales, wavelet,
                        sampling_period=1/fs)

# 4. Raw time–scale energy (no 1/Cψ normalization)
db = t[1] - t[0]
da = scales[1] - scales[0]
E_raw = np.sum(
    np.abs(coefs)**2 * (db * da / (scales[:, None]**2))
)
print(f"Raw time–scale energy (∫∫|W|²/(a²)db da): {E_raw:.6f}")

# 5. Estimate admissibility constant Cψ ≃ E_raw/E_time
Cpsi_est = E_raw / E_time
print(f"Estimated admissibility constant C_ψ ≃ {Cpsi_est:.6f}")

# 6. Verify normalized energy matches time-domain
E_norm = E_raw / Cpsi_est
print(f"Normalized time–scale energy: {E_norm:.6f}   <-- should ≃ Time-domain")

# 7. Inverse CWT (built-in if possible, else manual fallback)
def manual_icwt(coefs, scales, wname, Cpsi, t, db, da):
    wav = pywt.ContinuousWavelet(wname)
    # sample mother wavelet at scale=1
    psi_vals, psi_x = wav.wavefun(level=10)
    interp_psi = interp1d(psi_x, psi_vals,
                          bounds_error=False, fill_value=0.0)
    x_rec = np.zeros_like(t)
    for j, a in enumerate(scales):
        norm = a**1.5
        for i, b in enumerate(t):
            W = coefs[j, i]
            arg = (t - b) / a
            x_rec += W * (interp_psi(arg)/norm) * db * da
    return x_rec / Cpsi

if hasattr(pywt, 'icwt'):
    signal_rec = pywt.icwt(coefs, scales, wavelet,
                           sampling_period=1/fs)
else:
    print("⚠️ pywt.icwt not available, using slow manual inverse")
    signal_rec = manual_icwt(coefs, scales, wavelet,
                             Cpsi_est, t, db, da)

# 8. Reconstruction performance
mse = np.mean((signal - signal_rec)**2)
snr = 10 * np.log10(np.sum(signal**2) / np.sum((signal - signal_rec)**2))
print(f"Reconstruction MSE: {mse:.6e}")
print(f"Reconstruction SNR: {snr:.2f} dB")

# 9. Plot results
plt.figure(figsize=(10,3))
plt.plot(t, signal,     label='Original',    alpha=0.7)
plt.plot(t, signal_rec, label='Reconstructed',alpha=0.7)
plt.xlabel('Time [s]')
plt.ylabel('Amplitude')
plt.title('Original vs. Reconstructed Signal')
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()

```
# Output
<img width="2046" height="846" alt="image" src="https://github.com/user-attachments/assets/2dc6a59b-a7a3-47e8-b8e9-c9de5ffb9e59" />
