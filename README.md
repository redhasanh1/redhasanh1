# Hasan Iqbal

I build AI, ML, and full-stack systems, currently focused on inference performance, computer vision pipelines, and production AI. Open to internships and full-time roles.

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black)](https://developer.mozilla.org/en-US/docs/Web/JavaScript)
[![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Swift](https://img.shields.io/badge/Swift-FA7343?logo=swift&logoColor=white)](https://www.swift.org/)
[![Java](https://img.shields.io/badge/Java-007396?logo=openjdk&logoColor=white)](https://www.java.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TensorRT](https://img.shields.io/badge/TensorRT-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Node.js](https://img.shields.io/badge/Node.js-339933?logo=node.js&logoColor=white)](https://nodejs.org/)
[![Supabase](https://img.shields.io/badge/Supabase-3ECF8E?logo=supabase&logoColor=white)](https://supabase.com/)

---

## Selected work, at a glance

| | |
|---|---|
| **#156 of 356** | in the serving track of the Muse Spark Open Kernel Challenge (Meta, Paradigm): [my SGLang patch](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/156) served Muse Spark Open 1.59× faster than stock on an 8×H200 node |
| **PINN Humanoid** | full-size 3D-printed robot in progress: physics-informed neural networks, plus a vision-language brain fast enough to react in real time |
| **35×** | inference speedup on a 19B-parameter video diffusion model (RTX 5090) |
| **YOLOv8** | custom detector trained on 1,000+ annotated frames, deployed via TensorRT |
| **48** | transformer attention layers replaced with custom TensorRT engines |
| **1,247** | negotiations analyzed in a closed-loop learning system |
| **Web + iOS + Android** | one full-stack AI rental marketplace, all three sharing a single API |
| **9 waves** | of optimization experiments, successes and failures both publicly documented |
| **NFC + XRP Ledger** | smart-lock IoT capstone with on-chain authentication |
| **96 chains** | auto-traced by an OpenCV pipeline that finds where a charm can physically hang |

---

## Featured projects

### [Muse Spark Open Kernel Challenge](https://openkernelchallenge.dev) · Meta × Paradigm · **#156 of 356, serving track** · [my public PR](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/156)

**An open competition to make Meta's Muse Spark Open model run faster: first by beating SGLang's GPU kernels on an H200, then by patching SGLang itself to serve the model faster on a full 8×H200 node.**

- **Serving track: 1.59× the throughput of stock SGLang** at the same per user speed, ranked #156 of 356 public submissions. Lossless, and scored on hidden multi turn agentic coding conversations:

  | Users | 1 | 4 | 16 | 32 |
  |---|---:|---:|---:|---:|
  | Stock SGLang, tokens/s per GPU | 6,472 | 9,949 | 12,286 | 12,653 |
  | My patch, tokens/s per GPU | 9,864 | 15,056 | 20,342 | 20,946 |
  | Speedup | 1.52× | 1.51× | 1.66× | 1.66× |

- **How:** DFlash speculative decoding (8 draft tokens) with n gram drafting, custom CUDA kernels for fused gated attention decode and the NVFP4 MoE (Hopper WGMMA), NVLink SHARP (NVLS) collectives with fused GEMM plus all gather across 8 GPUs, sequence parallel prefill, prefill CUDA graphs, and a hierarchical KV cache. Pushed my scored result from 1.00× to 1.13×, 1.39×, 1.51×, 1.57× and finally 1.59× over eight days.
- **Kernel track: 1.39× over SGLang** on `muse_bf16_proj`, the BF16 projection layers at 1 to 256 tokens on one H200. Built an on GPU autotuner that races several kernel families per shape and keeps the fastest: lossless 12 bit weight repacking kernels, a cuBLASLt algorithm search, FlashInfer tinygemm, and my own router kernels (up to 4.9× faster than SGLang on the FP32 router).
- **Under real constraints.** I joined with only 3 days left to write and tune kernels, while the leaders had two weeks. In the serving track I only got **one scored run per day** on a shared 8×H200 node, waiting behind the top 50 kernel teams for a free node. There was no local H200, so every number came from the remote judge.

### [PINN Humanoid](https://github.com/redhasanh1/robotai) · [live site](https://site-production-8e40.up.railway.app)

**A physics-informed neural network robot. A full-size 3D-printed humanoid whose networks respect the robot's real physics, driven by a Cerebras vision-language model that answers fast enough to react in real time. Final-year capstone, in progress.**

<p align="center"><img src="robotai-hand.png" width="620" alt="robotai's right forearm and five-finger hand, assembled and pulled apart into its 32 parts"></p>

**The problem.** A robot that watches a camera and decides what to do next has to run a big vision-language model over and over. On normal GPUs each answer takes seconds, so most robots only "think" once in a while and hope the world did not change in between. That is why home robots feel slow and clumsy.

**The idea.** I'm leveraging Cerebras hardware, whose chips run these models many times faster than a GPU. robotai is built around that speed:

- **Two brains, two speeds.** A small neural network on the robot (trained on my own demonstrations with ACT / SmolVLA) moves the joints 30 to 50 times a second. A large vision-language model on Cerebras looks at the camera, plans the next step and checks if the last one worked, several times a second instead of once every few seconds.
- **It can try several plans and pick the best one.** Because each answer is so fast, the robot can ask the big model for many possible next moves and keep the best one, while it is still moving. On a GPU that would take too long to be useful.
- **It notices mistakes right away.** A dropped cup or a missed grab gets caught on the next check, not after the whole task has gone wrong.
- **You can talk to it while it works.** Saying "no, the blue one" changes the plan almost instantly.

**Why physics-informed.** Cheap servos and tendons are sloppy: lines stretch, gears have play, motors sag under load. Instead of hiding that with expensive parts, the low-level networks are trained with the robot's real physics built in (joint limits, tendon stretch, torque and gravity), so they stay accurate and safe on cheap hardware and need fewer demonstrations to learn.

**The body.**

- Life-size humanoid: arms and five-finger hands adapted from the open-source InMoov design, plus walking legs I designed in Blender. Every structural part is 3D printed.
- Tendon hands: servos in each forearm pull braided lines like muscles, run by an ESP32 and a PCA9685 board per hand.
- The live site shows the full robot in 3D and lets you pull the hand apart piece by piece.
- Parts list, print files and a week-by-week build plan are public on the site. The first hand parts are sliced and submitted for printing.

### [RoomFinderAI](https://github.com/redhasanh1/RoomFinderAI)

**An AI-powered rental marketplace that replies to inquiries in under 60 seconds, shows you the real monthly cost of a place instead of just the rent, and helps you negotiate with landlords using patterns learned from 1,247 past conversations.**

- Full-stack across **web (vanilla JS), iOS (SwiftUI), and Android (Java)**: all sharing a Node/Express + Supabase backend.
- Closed-loop learning system over 22 response templates with epsilon-greedy selection (top template: 82% win rate over 45 samples).
- Vision AI pricing model on **Cloudflare Workers AI (Llama 3.2 11B Vision)**: luxury score, money-feature extraction, suggested rent.
- 15+ external data feeds (RentCast, Walk Score, GreatSchools, FBI Crime, FEMA, NOAA, EPA, BLS, USGS, Google Distance Matrix) joined into per-listing market intelligence.
- 60+ REST endpoints, 27 SQL migrations with row-level security, real-time chat via Supabase Realtime, Stripe payments, Azure ID verification.

### [Video-Generator](https://github.com/redhasanh1/Video-Generator)

**Text-to-video inference performance project, took a 19B-parameter diffusion transformer from 295 seconds per clip to 8.4 seconds on a single RTX 5090.**

- **35× end-to-end speedup** across 9 documented "waves" of optimization. Every wave has a benchmark verdict; the failures got post-mortems too.
- **TensorRT attention engines** for all 48 transformer attention layers, lazy-loaded to avoid OOM (`TRTAttentionPatcher`).
- **FP8 GEMM** on Blackwell tensor cores, **SageAttention3** with FP4 quantization, **TeaCache** at 0.10 threshold, **torch.compile** with max-autotune and graph-break elimination.
- Documented failure post-mortems for 9 abandoned experiments (TGATE caching, DeepCache, AdaCache, 2:4 sparsity, K/V precomputation, and more), each with a written root cause.
- Built on top of Lightricks' LTX-2 foundation model. The optimization work and tooling are mine.

### [Neural-Video-Inpainting](https://github.com/redhasanh1/Neural-Video-Inpainting)

**Production-grade video object-removal pipeline. Detects, tracks, and reconstructs target regions across temporal sequences, built for distributed GPU cloud deployment.**

- Multi-model architecture: **YOLOv8** (custom-trained on 1,000+ annotated frames) → **SAM2** mask propagation → **ProPainter** temporal inpainting.
- ProPainter stack uses **RAFT optical flow**, **Focal Transformer attention**, and **DCNv4 deformable convolutions**: including custom DCNv4 CUDA kernels.
- TensorRT FP16/FP8 quantization end-to-end, GPU-accelerated NVDEC/NVENC preprocessing, FFmpeg reassembly with audio merge.
- Designed for horizontal scaling across distributed GPU workers.

### [Charm Bar](https://github.com/redhasanh1/charm-bar) · [live site](https://mbelitedesigns.com/pages/charm-bar): CV driven jewelry configurator

**A live Shopify storefront ([mbelitedesigns.com](https://mbelitedesigns.com)) whose charm builder figures out, from a product photo alone, where a charm can physically attach to each chain, and renders it at true physical scale.**

- **OpenCV / scikit image pipeline** turns a studio photo into attachment coordinates: HSV segmentation that rejects the drop shadow, thickness adaptive morphological bridging, hole filling, skeletonization + spur pruning, then an ordered walk of the chain.
- **Placement mode is inferred from chain construction**: link apertures for open link chains, metal gaps for beaded chains, width profile minima ("necks") for gem chains, and dangle only for solid weaves where nothing can hook through. Set stones are excluded by a clustered saturation test.
- **True physical scale in the browser**: the traced loop *is* the chain's real length, giving an exact mm↔pixel bridge, so a 9 mm and a 29 mm charm render at honest relative sizes and rescale with the chosen chain length.
- Per pixel hit testing, nearest attachment drop routing, and bail pivot collision response so crowded charms fan apart like real ones.
- Coordinates persist to Shopify metafields via an idempotent writer with automatic backups and dry run; ~1,500 products, 96 chains scanned.

### [DecentLock](https://github.com/StephanVorster/DecentLockFirmware)

**An NFC-controlled smart lock with on-chain authentication. Four-person Sheridan Computer Engineering Technology capstone, firmware on the lock device, mobile app on the user's phone, access rights mediated by the XRP Ledger.**

- Embedded **Python firmware** on the lock handling NFC tag reads, secure communication, and lock-state transitions, [`StephanVorster/DecentLockFirmware`](https://github.com/StephanVorster/DecentLockFirmware).
- **React Native mobile companion** ([`SheridanCapstoneApp-Staging3`](https://github.com/redhasanh1/SheridanCapstoneApp-Staging3)) for managing tags, granting access, and monitoring lock activity.
- **XRP Ledger** for user authentication, access rights are recorded on-chain so a shared device can be controlled by anyone the owner authorizes, without a central server in the middle.
- Hardware + firmware + mobile + ledger, a wider full-stack than most undergrad portfolio projects.

---

### [whoknows](https://github.com/redhasanh1/whoknows)

**A Chrome extension that auto-fills signup forms with traceable email aliases, so when spam arrives you know exactly which site leaked or sold your address. No relay servers, no account, no third party in your mail path.**

- **Manifest V3 extension in TypeScript**, detects signup forms in the page and injects a per-site alias on the fly.
- **Alias-per-site scheme** built on plus-addressing, so mail still lands in your existing inbox with zero forwarding infrastructure.
- **Zero telemetry by design**, nothing leaves the browser, which is the whole point of a privacy tool.
- 51 passing tests covering form detection and alias generation. MIT licensed.

---

## Smaller projects worth a look

- **[Chess Web App](https://github.com/KevinDang12/web-project)**: Full-stack browser chess game built with Kevin Dang. Real chess rules with move validation and win detection, drag-and-drop UX, accounts via Node/Express REST API, save/load/delete games per user, shared scoreboard, Vitest-tested server logic. Vanilla JS frontend, JSON-file persistence.
- **[Olympics Athlete Data Analysis](https://github.com/redhasanh1/RoomFinderAI/tree/main/data%20stufff/project-g4-hiqbal7-slmason-sthakkar11-eshahnaghi-main)**: Group project (4 people). Python data-cleaning pipeline over the Olympic Games datasets: schema validation, malformed-date repair, missing-value strategies, duplicate detection across athlete records. Light, but it's where I first started thinking carefully about data quality before touching production data systems.

---

## Earlier work

A timeline of where I was learning. Not flagship work, left here because portfolios should show the slope, not just the peak.

- **[CaseStudy1_1](https://github.com/redhasanh1/CaseStudy1_1)**: Kotlin Android case study (2023).
- **[Website](https://github.com/redhasanh1/Website)**: Call of Duty stats / records site (2024).
- **[ActualProject2](https://github.com/redhasanh1/ActualProject2)**, **[case](https://github.com/redhasanh1/case)**, **[new](https://github.com/redhasanh1/new)**: early exploration / learning repos (2022-2023).

---

## What I work with

| Languages | ML, vision, GPU | Backend, mobile, cloud |
|---|---|---|
| Python, JavaScript, TypeScript | PyTorch, TensorRT, ONNX | Node.js + Express |
| Swift, Java, Kotlin | CUDA, FP8 / FP4 quantization | Supabase (Postgres + Realtime + Auth) |
| SQL, HTML/CSS | torch.compile, SageAttention3 | SwiftUI (iOS), Java + Material 3 (Android) |
| Bash, PowerShell | YOLOv8, SAM2, ProPainter | Cloudflare Workers AI, Stripe, Azure (Document Intelligence + Face) |
|  | OpenAI / LLM prompt engineering | Docker, Railway, Git |

---

**Hasan Iqbal** · [github.com/redhasanh1](https://github.com/redhasanh1) · hasaniqbal2@hotmail.com
