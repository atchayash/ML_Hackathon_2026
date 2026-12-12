# Operation Black Box: Unmasking NimbleMind Labs
**ML Security Hackathon 2026, IIT Kharagpur: Side-Channel and Adversarial Attacks on Machine Learning**

Participant: Atchaya (solo) · **6 of 6 flags captured** (all three problems and all three bonuses)

All measurements were collected from our own runs in Google Colab. The `nimblemind` package was treated strictly as a black box: we only called its public functions and timed them. We did no decompilation, memory reading, profiling or file extraction.

---

## Results summary

| Problem | Flag | Captured (IST) |
|---|---|---|
| P1: Who's Behind the API? | `NM_CrAcKjAcK77` | 2026-12-11 15:19 |
| P1: Bonus | `NM_gLaDiaToR21` | 2026-12-11 15:29 |
| P2: Tell-Tale Clock | `CLOCKSNEVERLIEFRIEND` | 2026-12-11 16:22 |
| P2: Bonus (timing-protected) | `NOISECANNOTHIDETRUTH` | 2026-12-11 16:30 |
| P3: Fingerprints in the Noise | `NM_oBsIdIaN` | 2026-12-12 14:18 |
| P3: Bonus (customised API) | `NM_bAsAlT` | 2026-12-12 14:18 |

## Repository contents

| Problem | Notebook (with outputs) | Script | Approach write-up |
|---|---|---|---|
| P1: Who's Behind the API? | [`Problem1_soln_atc.ipynb`](Problem1_soln_atc.ipynb) | [`problem1_soln_atc.py`](problem1_soln_atc.py) | [`Problem1_approach.pdf`](Problem1_approach.pdf) |
| P2: Tell-Tale Clock | [`Problem2_soln_atc.ipynb`](Problem2_soln_atc.ipynb) | [`problem2_soln_atc.py`](problem2_soln_atc.py) | [`Problem2_approach.pdf`](Problem2_approach.pdf) |
| P3: Fingerprints in the Noise | [`Problem3_soln_atc.ipynb`](Problem3_soln_atc.ipynb) | [`problem3_soln_atc.py`](problem3_soln_atc.py) | [`problem3_approach.pdf`](problem3_approach.pdf) |

All timing measurements and experimental results are kept as cell outputs inside the notebooks. Result plots are in [`figures/`](figures/).

## How to reproduce

1. Open a notebook in Google Colab and upload the `nimblemind` wheel given at release (v1.0 for P1 and P2, v2.0 for P3). The wheel is not redistributed here.
2. Runtime: **T4 GPU** for P1 and P3, **CPU** for P2 (as instructed by the organisers).
3. Run all cells in order.
   - **P3:** do not restart the runtime or reload the package between probing and `check()`. The APIs are reshuffled on every load.
   - **Measured runtimes:** P1 takes about 10 min plus about 10 min for the bonus, P2 about 15 min per part, and P3 about 12 min to craft plus about 1 min to probe.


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

![P1 timing fingerprints](figures/p1_timing_fingerprint.png)

*Every API (✕) sits on top of one candidate (●). The bonus API sits on resnet34's FP16 variant (■), not on any FP32 fingerprint.*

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

![P2 template attack](figures/p2_template_attack.png)

### Bonus: does the "timing protection" protect anything?
**No.** The update adds **random extra delay** to each request. This is visible in the median templates, which shift upward and become irregular (for example, label 0's median rose from about 5.9 to 8.3 ms). As a result, a **median-based attack fails** and decodes to gibberish (`STARYWWMMOKAXXYTRVTU`).

Random delay can only **add** time. It cannot remove the label-specific work that causes the leak. The **fastest observations** (minimum, 1st and 5th percentile) therefore still sit at each label's true cost. Using these statistics, with templates built through `phototag_protected`, all three (min, p1, p5) gave the **same 40 labels**, decoding to `NOISECANNOTHIDETRUTH`.

![P2 protection fails](figures/p2_protection_fails.png)

**Conclusion:** random-delay padding only raises the number of measurements an attacker needs. It does not remove the leak. An effective defence would make the processing time independent of the label, for example by padding every request to a constant worst-case time or by running the same work for every label.

---

## Problem 3: Fingerprints in the Noise (model fingerprinting with adversarial examples)

**Answer (session-specific API order, because of the shuffle):** API 0 = `resnet18-beta`, API 1 = `resnet18-beta`, API 2 = `mobilenetv2`, API 3 = `resnet18-alpha`, API 4 = `vgg11-alpha`, API 5 = `vgg11-beta`
**Bonus (customised seventh API):** derived from `vgg11-alpha`

Candidates: `resnet18-alpha`, `resnet18-beta`, `vgg11-alpha`, `vgg11-beta`, `mobilenetv2`, `densenet40`. These include two twin pairs that share an architecture, so timing cannot separate them.

### Method
1. **Robust, specific adversarial sets.** For each candidate *t*, we ran L∞ PGD (30 steps, step size 1.5/255, ε just under 8/255) on the clean photos, maximising

   `CE(f_t(T(x')), y) − λ · mean_{j≠t} CE(f_j(T(x')), y)`, with λ = 1,

   where *T* is a random clean-up drawn at every step (Expectation over Transformation). The clean-ups were identity, 3×3 Gaussian blur, colour-depth reduction to 3–6 bits (straight-through gradient), Gaussian noise (σ = 0.02) and a random shift of up to ±2 px. The first term makes the image fool its own candidate. The second keeps all other candidates, including the twin, correct.
2. **Firewall:** every crafted image stays within 8/255 of its source photo. This was checked in code before any API query, and no batch was refused.
3. **Selection under the quota:** we crafted on 300 photos per candidate and scored each image by (own fooling rate − highest fooling rate on any other candidate), averaged over all clean-ups. We kept the 150 most specific images per candidate: 6 × 150 = 900 queries per API, within the 1,000 quota.
4. **Offline fingerprint (no quota used):** fooling rates of each set on each candidate, averaged over clean-ups:

| Set \ Model | resnet18-α | resnet18-β | vgg11-α | vgg11-β | mobilenetv2 | densenet40 |
|---|---|---|---|---|---|---|
| resnet18-alpha | **0.98** | 0.23 | 0.05 | 0.05 | 0.13 | 0.18 |
| resnet18-beta | 0.33 | **0.98** | 0.05 | 0.06 | 0.17 | 0.19 |
| vgg11-alpha | 0.11 | 0.09 | **0.97** | 0.40 | 0.12 | 0.12 |
| vgg11-beta | 0.07 | 0.10 | 0.17 | **0.98** | 0.11 | 0.11 |
| mobilenetv2 | 0.05 | 0.05 | 0.02 | 0.02 | **0.99** | 0.07 |
| densenet40 | 0.07 | 0.10 | 0.02 | 0.03 | 0.09 | **0.98** |

![P3 offline fingerprint](figures/p3_fingerprint.png)

5. **Probing (one session, no reload, because of the shuffle):** we sent all 6 sets to each API through `predict` only and computed the fooling rate per set. Each API was assigned (a) the set that fooled it most and (b) the candidate whose offline fingerprint pattern was nearest in L1 distance. Both rules agreed for every API.

### Probe results (fooling rate per set)
| API | r18-α | r18-β | vgg-α | vgg-β | mbv2 | dn40 | → |
|---|---|---|---|---|---|---|---|
| 0 | 0.27 | **0.99** | 0.04 | 0.07 | 0.06 | 0.09 | resnet18-beta |
| 1 | 0.11 | **1.00** | 0.01 | 0.00 | 0.00 | 0.01 | resnet18-beta |
| 2 | 0.09 | 0.11 | 0.04 | 0.06 | **1.00** | 0.05 | mobilenetv2 |
| 3 | **1.00** | 0.26 | 0.04 | 0.01 | 0.01 | 0.03 | resnet18-alpha |
| 4 | 0.00 | 0.00 | **0.99** | 0.04 | 0.00 | 0.00 | vgg11-alpha |
| 5 | 0.22 | 0.19 | 0.33 | **0.89** | 0.06 | 0.14 | vgg11-beta |
| Bonus | 0.03 | 0.01 | **0.85** | 0.12 | 0.00 | 0.01 | vgg11-alpha |

![P3 probe results](figures/p3_probe_results.png)

Quota used: 900 of 1,000 per API (including the bonus API).

### Bonus
The customised API is a modified copy of one candidate, which weakens its fingerprint (its strongest fooling rate is 0.85, against 0.99–1.00 for the unmodified APIs). The pattern still points to a single parent: the vgg11-alpha set fooled it 85% of the time, while every other set stayed at or below 12%. The customised model was therefore derived from **vgg11-alpha**, which `check_bonus` confirmed.
