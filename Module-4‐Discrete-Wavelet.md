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
