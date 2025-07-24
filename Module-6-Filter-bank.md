📋 Week 6: Filter Banks & Fast Wavelet Algorithms
📝 Outline
Goals

Two-Scale Relations → Filter Banks

Analysis (Decomposition) Filter Bank

Synthesis (Reconstruction) Filter Bank

Mallat’s Pyramid Algorithm

Computational Complexity

Example: One-Level DWT in Python

Exercises

<img width="1618" height="534" alt="image" src="https://github.com/user-attachments/assets/3dab2b68-38cd-4cc7-b751-7cae9d8e2a20" />
<img width="1516" height="692" alt="image" src="https://github.com/user-attachments/assets/c81ad378-eae1-4204-82ba-70789de63278" />
<img width="1230" height="676" alt="image" src="https://github.com/user-attachments/assets/6210d3d1-a142-4db8-b5ed-d374adf6cb58" />
<img width="1146" height="506" alt="image" src="https://github.com/user-attachments/assets/e293b008-f53a-4832-a10c-712024e2ad57" />
<img width="1616" height="712" alt="image" src="https://github.com/user-attachments/assets/c5a6af8d-3199-4de2-a50d-24de35a08f60" />
<img width="1388" height="584" alt="image" src="https://github.com/user-attachments/assets/0a5495c9-48d6-43df-9e6a-6d6ffab115fa" />

```text
a = x                  # a_0
for j in 0..J-1:
    a, d[j+1] = analysis_filter_bank(a)
# store a_J and all d’s

```

<img width="1356" height="608" alt="image" src="https://github.com/user-attachments/assets/edbb0aa3-a8f5-4e36-a2f8-5b36296970a6" />

```python
import numpy as np
import pywt

# sample signal
x = np.random.randn(1024)

# choose wavelet
wav = pywt.Wavelet('db4')
h, g = wav.dec_lo, wav.dec_hi       # analysis low-/high-pass
hr, gr = wav.rec_lo, wav.rec_hi    # reconstruction filters

# 1-level DWT via filter bank
# convolution + downsample
a1 = np.convolve(x, h, mode='full')[::2]
d1 = np.convolve(x, g, mode='full')[::2]

# one-level inverse DWT
# upsample + convolution + sum
up_a = np.zeros(2*len(a1)); up_a[::2] = a1
up_d = np.zeros(2*len(d1)); up_d[::2] = d1
x_rec = np.convolve(up_a, hr, mode='full') + np.convolve(up_d, gr, mode='full')
x_rec = x_rec[:len(x)]  # trim to original length

```
<img width="1664" height="484" alt="image" src="https://github.com/user-attachments/assets/fbed1392-6f72-4b07-8151-345b62a2b3eb" />
