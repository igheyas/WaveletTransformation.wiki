<img width="1724" height="802" alt="image" src="https://github.com/user-attachments/assets/fd3f6e7e-1e12-449c-b81d-4df4ed2f2c4b" />
# 1. Goals
- Define the Continuous Wavelet Transform and its parameters

- Understand how scale and translation control time–frequency resolution

- State the admissibility condition ensuring perfect reconstruction

- Build intuition for why wavelets localize energy in time and scale

<img width="1668" height="636" alt="image" src="https://github.com/user-attachments/assets/4f20458e-301e-4a49-823c-70cdb379fb86" />
<img width="1270" height="788" alt="image" src="https://github.com/user-attachments/assets/1d05755e-e75d-4b55-b02d-14ee822600d2" />
<img width="1368" height="962" alt="image" src="https://github.com/user-attachments/assets/2c27177a-d95e-4c2e-bfc7-41537592abda" />
<img width="1374" height="574" alt="image" src="https://github.com/user-attachments/assets/6a32f3cc-d559-46a9-b1c9-fdcc96425e1f" />
<img width="1320" height="472" alt="image" src="https://github.com/user-attachments/assets/fea993cf-a90f-4f3e-a7e4-9d344c022e07" />
<img width="1656" height="784" alt="image" src="https://github.com/user-attachments/assets/574d7e50-6c69-462d-a329-27d1bd38e7ee" />

# Populat Continuous Wavelets
<img width="1594" height="464" alt="image" src="https://github.com/user-attachments/assets/dd243bdc-7e48-4327-bb75-d36fdd148e80" />
<img width="1218" height="376" alt="image" src="https://github.com/user-attachments/assets/9375b965-da6a-4189-968f-d19be509f612" />
<img width="1426" height="322" alt="image" src="https://github.com/user-attachments/assets/ed67d89a-4a64-4c97-9b76-2f45abaa1413" />
<img width="1682" height="246" alt="image" src="https://github.com/user-attachments/assets/20e38896-a377-49e4-b409-ecd75f451466" />
<img width="1590" height="406" alt="image" src="https://github.com/user-attachments/assets/3a96a0bb-c791-4787-9b32-e5c2bc348403" />
<img width="1574" height="294" alt="image" src="https://github.com/user-attachments/assets/1df22c37-6672-4627-af6f-7b8bb86f1255" />


# Python Code

## Step1: List your installed continuous wavelets:

```python
import pywt
print(pywt.wavelist(kind='continuous'))

```

```python
# wavelet_experiment.py

import numpy as np
import matplotlib.pyplot as plt
import pywt
from scipy.signal import chirp

# 1. Generate a toy non‐stationary signal: a linear chirp + noise
fs = 1000               # sampling frequency (Hz)
T  = 1.0                # duration (seconds)
t  = np.linspace(0, T, int(fs * T), endpoint=False)
signal = chirp(t, f0=20, f1=200, t1=T, method='linear') \
         + 0.3 * np.random.randn(len(t))

# 2. Choose scales and wavelets for CWT
scales   = np.arange(1, 128)
wavelets = ['morl', 'mexh', 'gaus1', 'cgau1']   # replaced 'paul1' with 'cgau1'

# 3. Compute and plot the scalogram for each wavelet
for wname in wavelets:
    coefs, freqs = pywt.cwt(signal, scales, wname, sampling_period=1/fs)

    plt.figure(figsize=(10, 4))
    plt.imshow(
        np.abs(coefs),
        extent=[t[0], t[-1], scales[-1], scales[0]],
        cmap='jet',
        aspect='auto'
    )
    plt.title(f'CWT Scalogram – {wname}')
    plt.xlabel('Time [s]')
    plt.ylabel('Scale')
    plt.tight_layout()
    plt.show()

```
<img width="2068" height="782" alt="image" src="https://github.com/user-attachments/assets/3068cba9-be24-43ba-8a0c-93a74d0dc2f1" />
<img width="2024" height="800" alt="image" src="https://github.com/user-attachments/assets/a2be87b5-a659-4b30-82d0-8d9a980866e4" />
<img width="2100" height="802" alt="image" src="https://github.com/user-attachments/assets/033ce768-897b-4e0b-8389-9f6423675f1d" />
<img width="2138" height="818" alt="image" src="https://github.com/user-attachments/assets/946862fc-a882-4eb1-b4cf-8416a6cf6e9c" />

<img width="1316" height="740" alt="image" src="https://github.com/user-attachments/assets/5af0e709-9f5f-4b19-93af-90bcba80a379" />
<img width="1354" height="756" alt="image" src="https://github.com/user-attachments/assets/c7df5b45-cf38-4b53-be75-8842c512b826" />
<img width="888" height="874" alt="image" src="https://github.com/user-attachments/assets/6a0cf4c8-447c-4ac0-99fb-ca9dcf62b6e5" />
<img width="1016" height="608" alt="image" src="https://github.com/user-attachments/assets/2e780dc0-5b01-43cd-943f-a078de996727" />
<img width="1112" height="698" alt="image" src="https://github.com/user-attachments/assets/67e53d77-acf6-4f83-bf55-8853f5e9fe8d" />

---

```python
# signal is 1-D
length = signal.shape[0]
# or simply
length = len(signal)

print(f"signal length = {length}")

```
## Output
<img width="424" height="82" alt="image" src="https://github.com/user-attachments/assets/79068369-36d9-4a0a-a8e8-b4f67ab80fbd" />

```python
# Assuming `coefs` is a 2D NumPy array:
import numpy as np

# Example: coefs = np.random.randn(127, 1000)

# Get its shape
rows, cols = coefs.shape

print(f"Number of rows:    {rows}")
print(f"Number of columns: {cols}")

# Or in one line:
print(f"coefs has shape {coefs.shape[0]}×{coefs.shape[1]} (rows×columns)")

```
## Output
<img width="660" height="150" alt="image" src="https://github.com/user-attachments/assets/67f01061-24f9-47e8-adaf-67b3aa0d3077" />

<img width="1268" height="924" alt="image" src="https://github.com/user-attachments/assets/5f379370-5f07-4e1f-a75c-a6d37bada236" />
<img width="1744" height="900" alt="image" src="https://github.com/user-attachments/assets/eac51270-0997-4ffd-a57d-33dd4337166c" />

```python
# signal is 1-D
length = signal.shape[0]
# or simply
length = len(signal)
length1 = len(freqs)
length2 = len(t)

print(f"signal length = {length}")
print(f"freqs length = {length1}")
print(f"t length = {length2}")
```
## Output
<img width="462" height="138" alt="image" src="https://github.com/user-attachments/assets/09219141-5500-4ca3-8d75-3f7f463402df" />

---
# Change the scale

```python
# wavelet_experiment.py

import numpy as np
import matplotlib.pyplot as plt
import pywt
from scipy.signal import chirp

# 1. Generate a toy non‐stationary signal: a linear chirp + noise
fs = 1000               # sampling frequency (Hz)
T  = 1.0                # duration (seconds)
t  = np.linspace(0, T, int(fs * T), endpoint=False)
signal = chirp(t, f0=20, f1=200, t1=T, method='linear') \
         + 0.3 * np.random.randn(len(t))

# 2. Choose scales and wavelets for CWT
scales   = np.arange(1, 228)
wavelets = ['morl', 'mexh', 'gaus1', 'cgau1']   # replaced 'paul1' with 'cgau1'

# 3. Compute and plot the scalogram for each wavelet
for wname in wavelets:
    coefs, freqs = pywt.cwt(signal, scales, wname, sampling_period=1/fs)

    plt.figure(figsize=(10, 4))
    plt.imshow(
        np.abs(coefs),
        extent=[t[0], t[-1], scales[-1], scales[0]],
        cmap='jet',
        aspect='auto'
    )
    plt.title(f'CWT Scalogram – {wname}')
    plt.xlabel('Time [s]')
    plt.ylabel('Scale')
    plt.tight_layout()
    plt.show()
```

<img width="1042" height="544" alt="image" src="https://github.com/user-attachments/assets/7bc0f933-d440-4ae9-9ac5-a2330569a093" />
<img width="1194" height="754" alt="image" src="https://github.com/user-attachments/assets/a606357a-248c-45be-8b13-e268f4ee3998" />

---
```python
# wavelet_experiment.py

import numpy as np
import matplotlib.pyplot as plt
import pywt
from scipy.signal import chirp

# 1. Generate a toy non‐stationary signal: a linear chirp + noise
fs = 1000               # sampling frequency (Hz)
T  = 1.0                # duration (seconds)
t  = np.linspace(0, T, int(fs * T), endpoint=False)
signal = chirp(t, f0=20, f1=200, t1=T, method='linear') \
         + 0.3 * np.random.randn(len(t))

# 2. Choose scales and wavelets for CWT
scales   = np.arange(1, 1000)
wavelets = ['morl', 'mexh', 'gaus1', 'cgau1']   # replaced 'paul1' with 'cgau1'

# 3. Compute and plot the scalogram for each wavelet
for wname in wavelets:
    coefs, freqs = pywt.cwt(signal, scales, wname, sampling_period=1/fs)

    plt.figure(figsize=(10, 4))
    plt.imshow(
        np.abs(coefs),
        extent=[t[0], t[-1], scales[-1], scales[0]],
        cmap='jet',
        aspect='auto'
    )
    plt.title(f'CWT Scalogram – {wname}')
    plt.xlabel('Time [s]')
    plt.ylabel('Scale')
    plt.tight_layout()
    plt.show()

```

# Output
<img width="2062" height="768" alt="image" src="https://github.com/user-attachments/assets/b965079e-0fa0-4c03-be1d-b298bb9fe8ce" />
<img width="2034" height="748" alt="image" src="https://github.com/user-attachments/assets/d554e3bb-d42f-4b7f-a352-36d05f990606" />
<img width="2020" height="768" alt="image" src="https://github.com/user-attachments/assets/619b07ba-2414-4974-9a28-9181e851e163" />
<img width="2108" height="796" alt="image" src="https://github.com/user-attachments/assets/3273763b-7149-4861-a197-cf735c01976b" />
