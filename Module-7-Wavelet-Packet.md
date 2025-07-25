📋 Week 7: Wavelet Packets & Lifting Scheme
📝 Outline
Goals

Wavelet Packet Decomposition

Best‐Basis Selection

Lifting Scheme: Split–Predict–Update

Filter Bank Factorization

Example: 1D Wavelet Packet in Python

Exercises

1. Goals
By the end of this week you will:

Extend the DWT to a full binary tree of subbands (wavelet packets)

Learn how to pick an optimal basis from that tree via cost functions

Understand the lifting scheme for in-place, integer-to-integer, customizable wavelet transforms

See how any FIR filter bank can be factored into lifting steps

<img width="1620" height="728" alt="image" src="https://github.com/user-attachments/assets/18bbdad4-108c-4eaa-9754-28eed399b729" />
<img width="1570" height="754" alt="image" src="https://github.com/user-attachments/assets/e49da0c1-9b22-4f1e-9191-c55ebd450b2e" />
<img width="1226" height="812" alt="image" src="https://github.com/user-attachments/assets/1799e209-813b-443d-96b2-d2a7daf3f82d" />
<img width="1254" height="488" alt="image" src="https://github.com/user-attachments/assets/43e7c3a6-b855-4560-bcc4-f032b202522e" />
<img width="1642" height="664" alt="image" src="https://github.com/user-attachments/assets/c538096d-a48c-49d7-bc71-a6d06616a24e" />

🧠 What DWT does first:
In DWT, each step splits the signal into:

Low-frequency part (approximation)

High-frequency part (detail)

But only the low-frequency part gets split again at the next level.
So the tree looks like:

<img width="674" height="316" alt="image" src="https://github.com/user-attachments/assets/72695764-abaf-4fb1-90d9-3b7f7d1f273b" />
🌳 What Wavelet Packets do:
Wavelet packets go further!

✅ They also split the high-frequency parts!

That means:

Both low and high parts are decomposed at every level

The result is a full binary tree
<img width="608" height="314" alt="image" src="https://github.com/user-attachments/assets/e08d10df-a724-480a-aa0e-3fc3cbe71328" />

🎯 Why do this?
Wavelet packets let you:

Analyze both slow and fast changes in more detail

Better match the signal’s structure (like audio or EEG)

Choose the best path for compression or classification

<img width="1238" height="488" alt="image" src="https://github.com/user-attachments/assets/e599dedd-ea49-49d2-8d82-0845b8917496" />

---
Each part (low or high) gets split into two more parts:

Here's how it works:
At every level, both the low and high signals are passed through:

A low-pass filter → gives the new low part

A high-pass filter → gives the new high part

So each part splits into 2 new parts:

📦 Low → splits into: Low–Low (LL), Low–High (LH)

📦 High → splits into: High–Low (HL), High–High (HH)

So yes — ✅ two parts per split

If you go one level deeper, each of those also splits into 2 again.
Can you guess how many total parts you'll get at level 3?

(Each level doubles the number of parts. 😊)

---
So what happens next?
Let’s go step by step:

HL → passes through:

a low-pass filter → becomes HLL

a high-pass filter → becomes HLH

So:
<img width="1080" height="228" alt="image" src="https://github.com/user-attachments/assets/ace30004-dd1a-459b-a933-d1a80d3bfe6a" />

<img width="1374" height="780" alt="image" src="https://github.com/user-attachments/assets/0371946a-8e03-473c-ae50-7804e0049c70" />

🛠️ How do we divide a signal into low and high parts?
We use filters:

Low-pass filter:
Lets slow changes pass through → gives the approximation

High-pass filter:
Keeps fast changes (edges, detail) → gives the detail

These are like smart sieves that split the signal into:

🐢 Smooth part (low)

🐇 Jumpy part (high)

<img width="1394" height="634" alt="image" src="https://github.com/user-attachments/assets/c4407250-4b44-4551-8ca1-06ac718b7559" />

```python
low = downsample(convolve(x, low_pass_filter))
high = downsample(convolve(x, high_pass_filter))

```
This gives:

- A shorter version of the smooth signal (low)

- A shorter version of the details (high)

- And we repeat the process on each part!