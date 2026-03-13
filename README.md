# Diffusion Models: From First Principles to Physical Sciences

A self-contained series of Jupyter notebooks taking you from the mathematical foundations of diffusion models through image/audio/video generation and into scientific applications (weather forecasting, fluid dynamics, PDE emulation).

---

## Setup

```bash
# Install dependencies (uv handles the virtual environment automatically)
uv sync

# Register the kernel so VS Code and JupyterLab can find it
uv run python -m ipykernel install --user --name diffusion --display-name "Diffusion (uv)"

# Launch JupyterLab (optional — VS Code works great too)
uv run jupyter lab
```

In **VS Code**: open any `.ipynb` file, then select the **Diffusion (uv)** kernel in the top-right.

---

## Notebooks

### 01 — Core Concepts
`01_core_concepts.ipynb`

The mathematical foundations of diffusion models, from scratch.

- Forward process: $q(\mathbf{x}_t|\mathbf{x}_0) = \mathcal{N}(\sqrt{\bar\alpha_t}\mathbf{x}_0,\, (1-\bar\alpha_t)I)$
- Noise schedules: linear (Ho 2020) vs cosine (Nichol & Dhariwal 2021) — visualized and compared
- Reverse process: variational lower bound, ELBO, the simplified DDPM loss
- Score functions: $s(\mathbf{x}) = \nabla_\mathbf{x} \log p(\mathbf{x})$, Tweedie's formula
- DDIM: deterministic sampling, $\eta$ parameter, sub-step scheduling
- Live demos on 2D Swiss Roll data (pure numpy/matplotlib, no GPU needed)

**Key references:**
- [DDPM — Ho et al. 2020](https://arxiv.org/abs/2006.11239)
- [Score-Based Generative Models — Song & Ermon 2019](https://arxiv.org/abs/1907.05600)
- [Score SDEs — Song et al. 2020](https://arxiv.org/abs/2011.13456)
- [Improved DDPM — Nichol & Dhariwal 2021](https://arxiv.org/abs/2102.09672)
- [Yang Song's blog](https://yang-song.net/blog/2021/score/) — essential reading
- [Lilian Weng's blog](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)

---

### 02 — DDPM From Scratch
`02_ddpm_from_scratch.ipynb`

Implement DDPM end-to-end in PyTorch on a 2D dataset (trains in ~2 minutes on CPU).

- Linear noise schedule, $\alpha$/$\bar\alpha$ precomputation
- `q_sample`: forward noising with reparameterization
- Score network: MLP with **sinusoidal time embeddings** (same as Transformer positional encodings)
- Training loop: DDPM noise-prediction objective
- DDPM sampling: stochastic reverse process
- DDIM sampling: deterministic, works with 10–20 steps vs 200 for DDPM
- Denoising trajectory visualization

**Key references:**
- [DDPM](https://arxiv.org/abs/2006.11239)
- [DDIM — Song et al. 2020](https://arxiv.org/abs/2010.02502)
- [Annotated Diffusion (HuggingFace blog)](https://huggingface.co/blog/annotated-diffusion)

---

### 03 — U-Net Architecture and Attention
`03_unet_and_attention.ipynb`

The neural network backbone used in image diffusion models.

- U-Net history (Ronneberger 2015 → DDPM adaptation)
- `ResidualBlock` with GroupNorm + SiLU + time conditioning (FiLM)
- `MultiHeadSelfAttention2D`: spatial self-attention for 2D feature maps
- `CrossAttentionBlock`: how text embeddings control image features (Q from image, K/V from text)
- Why attention only at certain resolutions? O(N²) cost analysis
- 2D position embeddings
- Complete `UNet2D` implementation (~3M params, runs on CPU)
- `DiTBlock`: the Diffusion Transformer alternative to U-Net

**Key references:**
- [U-Net — Ronneberger et al. 2015](https://arxiv.org/abs/1505.04597)
- [Diffusion Models Beat GANs — Dhariwal & Nichol 2021](https://arxiv.org/abs/2105.05233)
- [DiT — Peebles & Xie 2023](https://arxiv.org/abs/2212.09748)
- [Attention Is All You Need — Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)

---

### 04 — Image Generation
`04_image_generation.ipynb`

From pixel-space diffusion to Stable Diffusion to Flow Matching.

- Pixel-space → latent-space: why compress first (8× spatial = 64× fewer ops per step)
- **Classifier-Free Guidance**: $\tilde\varepsilon = (1+w)\varepsilon_c - w\varepsilon_\emptyset$ — geometric visualization
- **Latent Diffusion Models**: KL-regularized VAE, perceptual loss, PatchGAN discriminator
- CLIP text conditioning: tokenize → 77×768 embeddings → cross-attention in U-Net
- Full Stable Diffusion pipeline diagram (encoder → latent → U-Net → decoder)
- img2img: partial noising + conditional denoising
- HuggingFace `diffusers` integration (ready to uncomment)
- SDXL, SD3 MMDiT, FLUX overview
- **Flow Matching** from scratch: straight paths, velocity target $v = \varepsilon - x_0$, 4-step sampling

**Key references:**
- [LDM / Stable Diffusion — Rombach et al. 2022](https://arxiv.org/abs/2112.10752)
- [CFG — Ho & Salimans 2022](https://arxiv.org/abs/2207.12598)
- [SD3 — Esser et al. 2024](https://arxiv.org/abs/2403.03206)
- [Flow Matching — Lipman et al. 2022](https://arxiv.org/abs/2210.02747)

---

### 05 — Audio Generation
`05_audio_generation.ipynb`

Diffusion models for speech, music, and general audio.

- **STFT and mel spectrograms** from scratch (numpy + scipy)
- Mel filterbanks: perceptual frequency scale, triangular filters
- **Griffin-Lim vocoder**: iterative phase reconstruction (numpy implementation)
- **WaveGrad / DiffWave**: diffusion directly on raw waveforms, FiLM conditioning
- **AudioLDM**: latent diffusion on mel spectrograms, CLAP text conditioning
- Forward diffusion on mel spectrograms (visualized)
- CLAP embedding space visualization
- Music-specific challenges: tempo, harmony, timbre
- HuggingFace AudioLDM2 snippet (ready to uncomment)

**Key references:**
- [WaveGrad — Chen et al. 2020](https://arxiv.org/abs/2009.00713)
- [DiffWave — Kong et al. 2020](https://arxiv.org/abs/2009.09761)
- [AudioLDM — Liu et al. 2023](https://arxiv.org/abs/2301.12503)
- [Stable Audio Open — Evans et al. 2024](https://arxiv.org/abs/2407.14358)

---

### 06 — Video Generation
`06_video_generation.ipynb`

Extending diffusion to temporally coherent video.

- Dimensional explosion: why video is 15–3000× harder than images
- **Temporal attention**: attend over T frames per spatial location — reshape `(B,C,T,H,W) → (B·H·W, T, C)`, full PyTorch implementation
- **Pseudo-3D convolutions**: spatial 2D + temporal 1D, identity initialization for inflation
- **Mini Video U-Net**: complete PyTorch implementation for `(B, C, T, H, W)` inputs
- Latent video diffusion: frame-by-frame spatial VAE + 3D causal VAE for temporal compression
- **Sora** spacetime patches: variable-length token sequences, DiT backbone
- CogVideoX, Wan2.1, Stable Video Diffusion overview
- Evaluation: FVD, CLIP frame similarity, optical flow smoothness
- HuggingFace CogVideoX snippet (ready to uncomment)

**Key references:**
- [Video Diffusion Models — Ho et al. 2022](https://arxiv.org/abs/2204.03458)
- [Video LDM — Blattmann et al. 2023](https://arxiv.org/abs/2304.08818)
- [Sora — Brooks et al. 2024](https://openai.com/research/video-generation-models-as-world-simulators)
- [CogVideoX — Yang et al. 2024](https://arxiv.org/abs/2408.06072)
- [Wan2.1 (2025)](https://arxiv.org/abs/2503.20314)

---

### 07 — Scientific Diffusion: Weather, Climate, and Fluids
`07_scientific_diffusion.ipynb`

**The flagship notebook.** Diffusion models as surrogate/emulator models for expensive physical simulations.

- Why diffusion beats deterministic emulators: ensembles, calibrated uncertainty, chaotic dynamics
- **GenCast** (Google DeepMind 2023): GNN + Transformer diffusion for global weather; beats ECMWF ENS
- **CorrDiff** (NVIDIA 2023): residual diffusion for precipitation downscaling 25km → 3km
- ERA5 dataset overview: ECMWF reanalysis, the de facto ML weather training data
- Turbulence super-resolution: recovering fine-scale eddies from coarse DNS/LES
- **Diffusion Posterior Sampling (DPS)**: reconstructing full fields from sparse observations
- Physical constraints: soft (loss penalty), hard (projection), equivariant architectures
- Spherical geometry: equirectangular vs icosahedral mesh (GraphCast/GenCast)
- **Hands-on demo**: conditional 1D diffusion emulator for the heat equation $u_t = \alpha u_{xx}$
  - Finite-difference solver generates training data
  - 1D U-Net with time + initial-condition conditioning
  - 30-member ensemble with spaghetti plot and 95% CI
  - CRPS and Power Spectral Density evaluation
- Evaluation metrics: RMSE, ACC, CRPS, spread/skill ratio, PSD

**Key references:**
- [GenCast — Price et al. 2023](https://arxiv.org/abs/2312.15796)
- [CorrDiff — Mardani et al. 2023](https://arxiv.org/abs/2309.15214)
- [GraphCast — Lam et al. 2023](https://arxiv.org/abs/2212.12794)
- [NeuralGCM — Kochkov et al. 2024](https://arxiv.org/abs/2311.07222)
- [Pangu-Weather — Bi et al. 2023](https://arxiv.org/abs/2211.02556)
- [WeatherBench 2 — Rasp et al. 2023](https://arxiv.org/abs/2308.15560)

---

## Suggested Learning Path

```
01 Core Concepts          ← start here; pure math, no GPU needed
02 DDPM From Scratch      ← get hands dirty; trains in ~2 min on CPU
03 U-Net and Attention    ← understand the architecture
04 Image Generation       ← full Stable Diffusion stack + flow matching
05 Audio Generation       ← spectrograms, WaveGrad, AudioLDM
06 Video Generation       ← temporal attention, Sora, CogVideoX
07 Scientific Diffusion   ← GenCast, CorrDiff, PDE emulation demo
```

You can run 01–02 on any machine. Notebooks 03–07 use PyTorch and are designed to run on CPU (small toy models), with `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` throughout so they automatically use a GPU if available.

---

## Key YouTube Resources

- **"What are Diffusion Models?"** — Ari Seff (Google Brain)
- **"Diffusion Models Beat GANs"** — Yannic Kilcher walkthrough
- **"Score-Based Generative Models"** — Yannic Kilcher
- **"Stable Diffusion in Code"** — various (search GitHub for karpathy-style walkthroughs)
- **"GenCast: Probabilistic weather forecasting"** — DeepMind talk (NeurIPS 2023)
- **"Video Diffusion Models"** — Yannic Kilcher

## Key Blogs

- [Yang Song — Score-based generative models](https://yang-song.net/blog/2021/score/) ← essential
- [Lilian Weng — What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
- [HuggingFace — The Annotated Diffusion Model](https://huggingface.co/blog/annotated-diffusion)
- [Calvin Luo — Understanding Diffusion Models: A Unified Perspective](https://arxiv.org/abs/2208.11970)
