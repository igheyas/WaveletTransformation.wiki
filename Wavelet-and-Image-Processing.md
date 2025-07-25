<img width="1292" height="640" alt="image" src="https://github.com/user-attachments/assets/862f0a89-9315-4028-b2e3-24c7dad2a66d" />
<img width="1300" height="924" alt="image" src="https://github.com/user-attachments/assets/c6ac0f1f-954a-4e1a-99d6-0e5e23baaa5f" />

```python
import pywt
# one‐level 2D DWT
cA, (cH, cV, cD) = pywt.dwt2(I, 'db2', mode='periodization')
# cA = LL, cH = LH, cV = HL, cD = HH

```

<img width="1488" height="694" alt="image" src="https://github.com/user-attachments/assets/a02a400e-fd4e-49c9-ba76-78198aeab866" />
<img width="1200" height="808" alt="image" src="https://github.com/user-attachments/assets/c7758f13-2793-43d5-81d2-f8fdf26ff976" />
<img width="1428" height="930" alt="image" src="https://github.com/user-attachments/assets/2bfd22b3-2f2e-4034-bd1b-37d9037f95aa" />
<img width="1360" height="796" alt="image" src="https://github.com/user-attachments/assets/cd5e38cc-ebc3-4666-9092-609cedbcafee" />
<img width="1594" height="990" alt="image" src="https://github.com/user-attachments/assets/10cd98a9-32b9-4d39-9b8a-2d7bbd4331d1" />
<img width="1042" height="748" alt="image" src="https://github.com/user-attachments/assets/d25c0844-b219-4257-90e5-63d004b06953" />
<img width="1134" height="530" alt="image" src="https://github.com/user-attachments/assets/9f82b408-824a-4a5f-8a5f-afaacf8f18f2" />
<img width="1582" height="680" alt="image" src="https://github.com/user-attachments/assets/425e65ef-2d6b-46f8-b92d-3d3d68c73ca5" />
<img width="1696" height="952" alt="image" src="https://github.com/user-attachments/assets/6bf0a1d4-35b0-4597-b41e-65557b3e81b0" />
---

```python
# wavelet_image_demo_levels.py

import numpy as np
import matplotlib.pyplot as plt
import pywt
from PIL import Image

# 1) Load image as grayscale float in [0,1]
img = Image.open('i1.jpg').convert('L')
I   = np.array(img, dtype=float)/255.0

# 2) Add Gaussian noise for denoising demo
sigma_noise = 0.1
I_noisy = I + sigma_noise*np.random.randn(*I.shape)
I_noisy = np.clip(I_noisy, 0, 1)

# 3) Settings
wavelet = 'db6'
levels  = 2
mode    = 'periodization'

# 4) Full 2‐level decomposition
coeffs2 = pywt.wavedec2(I_noisy, wavelet, mode=mode, level=levels)
cA2, (cH2, cV2, cD2), (cH1b, cV1b, cD1b) = coeffs2

# 5) 1‐level decomposition to get level‐1 approximation
coeffs1 = pywt.wavedec2(I_noisy, wavelet, mode=mode, level=1)
cA1, (cH1, cV1, cD1) = coeffs1

# 6) Plot everything
fig, axes = plt.subplots(levels+1, 4, figsize=(12, 3*(levels+1)))

# Row 0: Original & Noisy
axes[0,0].imshow(I,       cmap='gray'); axes[0,0].set_title('Original'); axes[0,0].axis('off')
axes[0,1].imshow(I_noisy, cmap='gray'); axes[0,1].set_title('Noisy');    axes[0,1].axis('off')
axes[0,2].axis('off'); axes[0,3].axis('off')

# Row 1: Level-2 subbands
row = axes[1]
row[0].imshow(cA2, cmap='gray'); row[0].set_title('LL₂');   row[0].axis('off')
row[1].imshow(cH2, cmap='gray'); row[1].set_title('LH₂');   row[1].axis('off')
row[2].imshow(cV2, cmap='gray'); row[2].set_title('HL₂');   row[2].axis('off')
row[3].imshow(cD2, cmap='gray'); row[3].set_title('HH₂');   row[3].axis('off')

# Row 2: Level-1 subbands
row = axes[2]
row[0].imshow(cA1, cmap='gray'); row[0].set_title('LL₁');   row[0].axis('off')
row[1].imshow(cH1, cmap='gray'); row[1].set_title('LH₁');   row[1].axis('off')
row[2].imshow(cV1, cmap='gray'); row[2].set_title('HL₁');   row[2].axis('off')
row[3].imshow(cD1, cmap='gray'); row[3].set_title('HH₁');   row[3].axis('off')

plt.tight_layout()
plt.show()

# 7) Denoising: threshold detail coefficients (universal soft)
sigma_est = np.median(np.abs(cD1)) / 0.6745
T         = sigma_est * np.sqrt(2*np.log(I.size))

# apply soft threshold to **all** detail bands at both levels
thr_coeffs2 = [cA2,
               (pywt.threshold(cH2,T,'soft'),
                pywt.threshold(cV2,T,'soft'),
                pywt.threshold(cD2,T,'soft')),
               (pywt.threshold(cH1b,T,'soft'),
                pywt.threshold(cV1b,T,'soft'),
                pywt.threshold(cD1b,T,'soft'))]

I_denoised = pywt.waverec2(thr_coeffs2, wavelet, mode=mode)
I_denoised = np.clip(I_denoised, 0, 1)

# 8) Show noisy vs. denoised
plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.imshow(I_noisy, cmap='gray');    plt.title(f'Noisy (σ={sigma_noise})'); plt.axis('off')
plt.subplot(1,2,2)
plt.imshow(I_denoised, cmap='gray'); plt.title(f'Denoised (T={T:.3f})');    plt.axis('off')
plt.tight_layout()
plt.show()

```

# Output:
<img width="1746" height="868" alt="image" src="https://github.com/user-attachments/assets/21f711f2-e4b7-4539-84f4-3e7481de9a3c" />
<img width="1802" height="916" alt="image" src="https://github.com/user-attachments/assets/c115dd87-ed78-4bb4-8f0c-71f9540fa7c9" />

[Future Work](https://github.com/igheyas/WaveletTransformation/wiki/Future-work)
