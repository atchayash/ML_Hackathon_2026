# Operation Black Box: Unmasking NimbleMind Labs
**ML Security Hackathon 2026, IIT Kharagpur: Side-Channel and Adversarial Attacks on Machine Learning**

Participant: Atchaya (solo)

All measurements were collected from our own runs in Google Colab. The `nimblemind` package was treated strictly as a black box: we only called its public functions and timed them. We did no decompilation, memory reading, profiling or file extraction.

---

## Results summary

| Problem | Flag | Captured (IST) |
|---|---|---|
| P1: Who's Behind the API? | `NM_CrAcKjAcK77` | 2026-12-11 15:19 |
| P1: Bonus | `NM_gLaDiaToR21` | 2026-12-11 15:29 |
| P2: Tell-Tale Clock | `CLOCKSNEVERLIEFRIEND` | 2026-12-11 16:22 |
| P2: Bonus (timing-protected) | `NOISECANNOTHIDETRUTH` | 2026-12-11 16:30 |
| P3: Fingerprints in the Noise | _TBD_ | _TBD_ |
| P3: Bonus | _TBD_ | _TBD_ |

## Repository contents

| File | Description |
|---|---|
| `P1_WhosBehindTheAPI.ipynb` | Problem 1 notebook (T4 GPU), with all outputs |
| `P2_TellTaleClock.ipynb` | Problem 2 notebook (CPU runtime), with all outputs |
| `P3_FingerprintsInTheNoise.ipynb` | Problem 3 notebook (to be added) |
| `data/` | Raw timing measurements (`.npz`), where available |

---

## Problem 1: Who's Behind the API? (model fingerprinting by timing)

**Answer:** API 0 = `resnet50`, API 1 = `mobilenet_v2`, API 2 = `vgg11`, API 3 = `densenet121`, API 4 = `resnet50`
**Bonus (sixth API):** `resnet34`, running in **FP16 (half precision)**

### Method
1. **Measurement (Colab T4 GPU):** 30 warm-up calls (discarded), then 200 timed calls per setting with `time.perf_counter_ns()`, with `torch.cuda.synchronize()` before and after every call. Garbage collection was disabled during timing.
2. **Fingerprints:** all 8 torchvision candidates (random weights; weights do not affect timing) and all 5 APIs at **batch sizes 1, 8 and 32**.
3. **Matching:** for each API and candidate, we computed the Wasserstein distance between the timing distributions, normalised by the candidate's median and summed over batch sizes. Each API was assigned to its nearest candidate.
4. Batch-1 timings are dominated by kernel-launch overhead and were treated as weak evidence. The model's real workload separates clearly at batch sizes 8 and 32.

### Key measurements (median, ms)

| | b=1 | b=8 | b=32 |
|---|---|---|---|
| resnet50 | 5.99 | 25.54 | 89.19 |
| API 0 | 6.11 | 27.57 | 96.45 |
| API 4 | 6.10 | 27.53 | 96.34 |
| mobilenet_v2 | 5.13 | 7.37 | 28.98 |
| API 1 | 6.73 | 7.39 | 29.00 |
| vgg11 | 6.08 | 37.35 | 81.89 |
| API 2 | 6.31 | 39.28 | 84.26 |
| densenet121 | 14.40 | 26.95 | 92.57 |
| API 3 | 14.68 | 27.04 | 92.79 |

### Bonus: what changed and how we handled it
The sixth API ran much faster than its FP32 fingerprint suggested (b=8: 7.44 ms, b=32: 24.89 ms). Compared directly with the FP32 fingerprints, it looks like `mobilenet_v2` or `resnet18`, which is the trap the brief warns about. We fingerprinted every candidate again under alternative deployment settings: **FP16**, **channels_last** and **cudnn.benchmark**. We then ranked each (model, setting) pair by:
- **Absolute distance** in log-median time (b=8, 32), and
- **Shape distance**: the log-time slope from b=8 to b=32, which does not depend on constant speed-ups.

`resnet34` in FP16 (b=8: 7.7 ms, b=32: 25.9 ms) ranked first under **both** measures. Absolute distance was 0.073 against 0.138 for the runner-up, and shape distance was 0.005 against 0.022. The changed setting is therefore **half precision (FP16)**, which roughly halves resnet34's runtime on the T4's tensor cores.

---

## Problem 2: Tell-Tale Clock (class-label leakage through timing)

**Main message:** `CLOCKSNEVERLIEFRIEND` ("CLOCKS NEVER LIE, FRIEND")
Labels: `0 2 1 1 1 4 0 2 1 0 1 8 1 3 0 4 2 1 0 4 1 7 1 1 0 8 0 4 0 5 1 7 0 8 0 4 1 3 0 3`

**Bonus message:** `NOISECANNOTHIDETRUTH` ("NOISE CANNOT HIDE TRUTH")
Labels: `1 3 1 4 0 8 1 8 0 4 0 2 0 0 1 3 1 3 1 4 1 9 0 7 0 8 0 3 0 4 1 9 1 7 2 0 1 9 0 7`

### Method: profiled template attack
1. **Profiling:** for each of the 10 labels, we timed `nm.p2.phototag` on 10 example photos, repeated over 6 interleaved rounds. Each label's template is a low percentile of its timing distribution.
2. **Attack:** we timed each of the 40 secret requests 600 times (100 per round), **interleaved with template collection** so that slow CPU drift affects templates and secrets equally.
3. **Matching with constrained decoding:** each pair of labels must encode a number from 00 to 25, so the first label of each pair must be 0, 1 or 2. For each pair we chose the (a, b) that minimised the total distance to the templates.
4. **Statistic:** a first attempt using the median and 200 repetitions was partly garbled (`CLOH?SNE??RLIE?RIEN?`), because CPU noise (std 1 to 5 ms) was larger than the gaps between labels (about 0.3 ms). Switching to the **5th percentile** with interleaved timing and more repetitions recovered all 40 labels. The unconstrained and constrained decodings were identical.

### Templates (5th percentile, ms)
| Label | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| p5 | 5.614 | 5.063 | 5.934 | 6.259 | 4.461 | 4.750 | 5.341 | 7.102 | 6.493 | 6.823 |

### Bonus: does the "timing protection" protect anything?
**No.** The update adds **random extra delay** to each request. This is visible in the median templates, which shift upward and become irregular (for example, label 0's median rose from about 5.9 to 8.3 ms). As a result, a **median-based attack fails** and decodes to gibberish (`STARYWWMMOKAXXYTRVTU`).

Random delay can only **add** time. It cannot remove the label-specific work that causes the leak. The **fastest observations** (minimum, 1st and 5th percentile) therefore still sit at each label's true cost. Using these statistics, with templates built through `phototag_protected`, all three (min, p1, p5) gave the **same 40 labels**, decoding to `NOISECANNOTHIDETRUTH`.

**Conclusion:** random-delay padding only raises the number of measurements an attacker needs. It does not remove the leak. An effective defence would make the processing time independent of the label, for example by padding every request to a constant worst-case time or by running the same work for every label.

---

## Problem 3: Fingerprints in the Noise (adversarial fingerprinting)
_To be added after release._

