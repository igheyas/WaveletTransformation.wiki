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

---
Let’s explain the Best-Basis Selection in wavelet packets in simple, clear steps. 🌳✨

🎯 What’s the problem?
In a wavelet packet tree, we get lots of nodes (lots of time-frequency components).

But:

Not all nodes are equally useful!
Some contain very little signal, others are noisy or redundant.

💡 What’s the goal?
Choose the best set of nodes (a “basis”) to represent the signal efficiently.

We want the fewest pieces with the most important information.

🧠 What does the algorithm do?
This is called the Coifman–Wickerhauser Best-Basis Algorithm.
Here’s how it works, step by step:

<img width="1288" height="560" alt="image" src="https://github.com/user-attachments/assets/ee35ae96-9b82-4a25-9e40-e210ecca13fa" />
<img width="1412" height="582" alt="image" src="https://github.com/user-attachments/assets/2d062c38-88ae-4e3d-9e30-13fd6911c313" />

<img width="1130" height="408" alt="image" src="https://github.com/user-attachments/assets/38626f11-c8bc-4a80-8ad3-0dd3d74d02b9" />

🌳 What do we get?
A pruned wavelet packet tree — a best-basis — that:

Minimizes some cost (like entropy or energy)

Keeps only the most informative nodes

Gives you a highly efficient and adaptive signal representation

🧾 In plain words:
The algorithm automatically picks the best “blocks” of the wavelet tree to represent the signal — using fewer pieces but keeping the important stuff.

 Let’s go step by step and look at some common cost functions used in best-basis selection — and explain every symbol clearly. 🧠✨

🎯 Goal of a cost function:
We want to assign a number (cost) to each node —
lower cost means "better" for keeping in the final wavelet packet basis.

📏 Common Cost Functions:

<img width="1194" height="684" alt="image" src="https://github.com/user-attachments/assets/6c43032b-6bd9-481d-a092-16b7023c58c6" />

<img width="1414" height="766" alt="image" src="https://github.com/user-attachments/assets/389c71cb-8a00-4603-9ded-28a84ee5e1c6" />
<img width="1350" height="522" alt="image" src="https://github.com/user-attachments/assets/40240496-d6a7-4702-8db3-919b62cfee92" />
<img width="1474" height="630" alt="image" src="https://github.com/user-attachments/assets/9d611e6b-d959-419e-9f9b-31c3c5f25fc5" />

---
🔧 What is the Lifting Scheme?
The lifting scheme is a simple, efficient way to build wavelet transforms — without complex filters.

It breaks the transform into 3 small steps:
👉 Split – Predict – Update

And it helps you do:

Faster computation

Less memory use

Custom wavelets (like CDF 5/3 for JPEG-2000)


<img width="936" height="808" alt="image" src="https://github.com/user-attachments/assets/e92822c9-133a-4146-8fed-54120c6f625d" />

<img width="1262" height="830" alt="image" src="https://github.com/user-attachments/assets/d65a97c5-3b3e-4c27-abda-54af60df5cb5" />
<img width="1288" height="842" alt="image" src="https://github.com/user-attachments/assets/4ac1dfbb-3136-4564-8811-dcb879915fe0" />
<img width="1456" height="824" alt="image" src="https://github.com/user-attachments/assets/cc3771bc-64d7-49f2-82ba-b25672a106fc" />

🎯 Why is this powerful?
✅ It's fast — just adds, subtracts, multiplies
✅ It works in-place (less memory)
✅ It's invertible — you can go back exactly
✅ It’s the foundation for JPEG-2000 lossless compression