# Day 2: Parallel Computing, Deep Learning Foundations, and Materials Microstructure Classification

**Workshop:** International Workshop on Deep Learning for Materials Science (DLMS-2026)
**Date:** 23 Jestha 2083 (BS) | Butwal, Nepal
**Author:** Nabin Pandey | Tri-Chandra Multiple Campus, Tribhuvan University
**Repository:** [github.com/nabinpandey16](https://github.com/nabinpandey16)

---

## Overview

Day 2 was the densest day of DLMS-2026. We covered GPU parallel computing with CUDA, functional materials science, quantum simulations, symmetry breaking in quantum materials, deep learning foundations with live Python practice, and a full hands-on CNN workshop for microstructure phase classification. By end of day I had written and executed my first CUDA kernel on a real GPU, built and trained a CNN from scratch in PyTorch, and practiced NumPy and Pandas on Colab. The thread connecting all of it: modern materials science is computationally inseparable from HPC and deep learning.

---

## Session Summaries

### Session 1: CUDA, OpenMP, and OpenMPI — Dr. Dhiraj K. Pandey (PhD)

This was the technical deep-dive session of the day. The core topic was **parallel computing** — specifically how to write programs that run on GPUs using CUDA.

#### What is CUDA?

**CUDA** stands for **Compute Unified Device Architecture**. It is a parallel computing platform and programming model developed by NVIDIA that lets you write C/C++ code that executes on the GPU.

The mental model that helped me most:

```
CPU: A few powerful cores — good at complex sequential logic.
GPU: Thousands of tiny cores — built for doing the same thing on many data points simultaneously.
```

Neural networks, molecular dynamics simulations, DFT calculations — all of these reduce to massive matrix operations that map perfectly onto GPU parallelism.

#### Host Code vs Device Code

CUDA programs have two distinct execution spaces:

| Term | Where It Runs | Role |
|------|---------------|------|
| **Host code** | CPU | Controls program flow, memory management, data transfer |
| **Device code (kernel)** | GPU | The actual parallel computation |

Source files use the `.cu` extension and are compiled with `nvcc` (NVIDIA CUDA Compiler).

#### My First CUDA Program — Executed on a Real T4 GPU

This is the actual code I wrote and ran during the workshop on Google Colab (ANRC 2026 CUDA notebook). The GPU was a Tesla T4.

**Step 1: Check CUDA version**

```bash
!nvcc --version
```

Output:
```
nvcc: NVIDIA (R) Cuda compiler driver
Cuda compilation tools, release 12.8, V12.8.93
```

**Step 2: Check GPU details**

```bash
!nvidia-smi
```

Output confirmed: **Tesla T4**, 15360 MiB memory, CUDA 13.0 driver.

**Step 3: Write and compile the kernel**

```c
%%writefile hello.cu
#include<stdio.h>

__global__ void hello()
{
   printf("Hello from Butwal: %u, thread:%u\n", blockIdx.x, threadIdx.x);
}

int main()
{
    hello<<<2,5>>>();      // 2 blocks, 5 threads each = 10 total threads
    cudaDeviceSynchronize();
    return 0;
}
```

```bash
!nvcc -arch=sm_75 hello.cu -o hello
!./hello
```

The output printed "Hello from Butwal" from **block 0, threads 0-4** and **block 1, threads 0-4** — 10 parallel threads running simultaneously. Seeing this work on an actual GPU was the moment CUDA clicked for me.

**Step 4: Scale it up**

```c
hello<<<20, 5000>>>();   // 20 blocks × 5000 threads = 100,000 parallel threads
```

This ran silently — 100,000 threads, no visible output because the printf buffer saturated. The key lesson: GPU parallelism is real and immediate, not abstract.

#### Key CUDA Concepts

```mermaid
graph TD
    A[Your .cu source file] --> B[nvcc compiler]
    B --> C[Host binary CPU code]
    B --> D[Device binary PTX / SASS]
    C & D --> E[Single executable]
    E --> F{Runtime}
    F --> G[CPU executes host code]
    F --> H[GPU executes kernel <<<blocks, threads>>>]
```

**Kernel launch syntax explained:**

```c
kernel<<<numBlocks, threadsPerBlock>>>(args);
//        ^                ^
//        how many         how many threads
//        thread blocks    per block (max 1024)
```

Total threads = `numBlocks × threadsPerBlock`. The GPU schedules all of them in parallel.

**`-arch=sm_75`** specifies the target GPU compute capability. T4 is sm_75 (Turing architecture). A100 is sm_80.

#### GPU Models at the Workshop

| GPU | Architecture | Compute Cap | Key Use |
|-----|-------------|-------------|---------|
| T4 | Turing | sm_75 | Inference, light training (used in our Colab) |
| A100 | Ampere | sm_80 | Large-scale DL training |
| H100 | Hopper | sm_90 | Frontier AI |
| L4 | Ada Lovelace | sm_89 | Inference, video |

#### HPC Environment: `module purge`

```bash
module purge        # clear all loaded environment modules
module load cuda/12.8 python/3.10   # load what you actually need
```

This command is essential on SLURM-based HPC clusters. Loading conflicting module versions is a common source of silent failures in research workflows.

#### OpenMP and OpenMPI

Briefly mentioned as CUDA's companion parallelism tools:

```mermaid
graph LR
    P[Scientific Problem] --> A{Parallelism type?}
    A -->|Multi-thread, single machine CPU| B[OpenMP]
    A -->|GPU-acceleratable| C[CUDA]
    A -->|Multi-node cluster| D[OpenMPI]
    B & C & D --> E[Faster computation]
```

#### Real-World CUDA Applications

- **AI/DL** — PyTorch and TensorFlow use CUDA under the hood for all GPU operations
- **Cryptography and Blockchain** — hash computations are embarrassingly parallel
- **Video processing** — per-frame operations
- **Materials science** — MD simulations (NAMD uses GPU), DFT codes (VASP, Quantum ESPRESSO have GPU backends)

---

### Session 2: Functional Ceramic and Polymeric Materials — Ram Jeewan Yadav, PhD

**Affiliation:** MCRL, Chemistry Department

This talk covered the **research roadmap in functional materials** with a focus on ceramics and polymers engineered for specific properties.

#### Research Roadmap: Perovskites and Complex Oxides

**Perovskites** have the crystal structure ABX₃ and are one of the hottest research areas in materials science right now:

- Tunable bandgap → solar cells with record efficiencies approaching silicon
- Ferroelectric behavior → memory devices
- Piezoelectric → sensors and actuators

**Tailoring structures toward complex oxides** means engineering the crystal lattice at the atomic level to tune dielectric, magnetic, or optical properties. This is where DFT and quantum simulation (Sessions 3 and 4) become essential tools.

#### Applications

- **Wireless communication** — ceramic dielectric resonators control signal filtering in 5G antennas
- **Microwave resonators** — critical components in satellite communication
- **Synthesis workflow:** synthesize → SEM characterization → XRD → dielectric measurement → property optimization

#### SAP from Pakuri Plants

One of the more surprising segments: **Super Absorbent Polymers (SAP)** derived from **Pakuri plants** (a local Nepali plant species). The global SAP market size is reportedly larger than Nepal's entire GDP. This was a striking data point, and it reframes how we think about biopolymer research opportunities in Nepal. The materials are literally growing in our forests.

---

### Session 3: Quantum Simulation of Functional Materials — Dr. Dinesh Acharya

**Affiliation:** Shandong University

Dr. Acharya works on quantum simulation of functional materials, from nanoclusters all the way up to **MOFs (Metal-Organic Frameworks)** — porous crystalline materials with enormous surface areas used in gas storage, catalysis, and drug delivery.

#### Time-Dependent DFT (TDDFT)

Standard DFT gives you ground state properties. **TDDFT** extends this to time-dependent (excited state) phenomena:

- Optical absorption spectra
- Charge transfer dynamics
- Photochemical processes

This is how you compute "what color will this material be" or "how will it respond to laser excitation" — which matters enormously for solar cell design.

#### HPC Resources

Dr. Acharya mentioned his HPC access for running these simulations:

- **Total cores:** 3,224
- **Total memory:** 7,562 GB

This puts the computational scale into perspective. A single DFT calculation on a 100-atom periodic system with spin-orbit coupling and multiple k-points can take days even on a cluster of this size.

---

### Session 4: Symmetry Breaking in Quantum Materials — Dr. Kimaru Joshi

**Affiliation:** Shri Ramasamy Memorial University

This session was theoretically rich — the **fundamental role of symmetry breaking** in functional quantum materials for next-generation energy applications.

#### Why Symmetry Breaking Gives You Useful Materials

In physics, symmetry and broken symmetry are everything:

| Broken Symmetry | Emergent Property | Application |
|-----------------|-------------------|-------------|
| Inversion symmetry | Ferroelectricity, piezoelectricity | Sensors, memory |
| Time-reversal symmetry | Magnetism | Data storage |
| Gauge symmetry | Superconductivity | Zero-resistance cables |
| Lattice translation | Topological phases | Quantum computing |

For energy applications (solar cells, thermoelectrics, batteries), engineering these phases through controlled symmetry breaking is the frontier.

#### Electronic Structure Methods Compared

| Method | Physical Idea | Cost | Best For |
|--------|---------------|------|----------|
| **Hartree-Fock (HF)** | Each electron sees the average field of all others (mean-field) | O(N⁴) | Small molecules, exchange energy |
| **DFT** | Uses electron density ρ(r) as fundamental variable; XC functional approximates correlation | O(N³) | Ground state of large systems |
| **Many-body (GW, DMFT)** | Explicitly treats electron-electron interactions via Green's functions | Very high | Strongly correlated systems, band gaps |

The session also emphasized **temperature dependence and Gibbs free energy** — because phase stability at operating temperatures (not just 0 K) determines whether your material actually works in a device.

---

### Session 5: Journey Through Materials Science — Prof. Rameshwar Adhikari

**Affiliation:** RECAST, Tribhuvan University

This was the most personally moving talk of the day. Prof. Adhikari — described in my notes as a *"cool, enthusiast, poet by heart, good at story-telling"* — gave a talk that covered the journey from ancient crafts to modern materials science, with Nepal at the center.

#### Nepali Kagaj (Lokta Paper) as a Research Subject

Traditional Nepali Kagaj is made from the bark of the Lokta bush (*Daphne bholua*), found in Nepal's mid-hills. When you analyze its fiber structure scientifically:

- High cellulose content with natural antimicrobial properties
- Unique fiber entanglement giving exceptional tensile strength for its weight
- Compatible with biomedical scaffolding applications

The "Golden word on Nepali paper" framing — documenting heritage on the same material that embodies it — resonated as both science and culture.

#### Fibers for Biomedical Applications

Traditional plant fibers, characterized and processed:

- **Wound healing** — cellulosic scaffolds absorb exudate and support cell proliferation
- **Bone tissue engineering** — fiber composites can mimic the extracellular matrix (ECM), guiding cell attachment and differentiation

#### Araniko and Historical Engineering

Prof. Adhikari mentioned **Araniko** — the 13th-century Nepali architect who built the White Pagoda in Beijing — as an example of deep Nepali scientific heritage. The note about underground water tap systems with irrigation is particularly striking: hydraulic engineering in medieval Nepal, centuries before modern infrastructure.

We don't teach this. We should.


Applying deep learning to **digitize and preserve Tantric knowledge systems** in Nepal. This session combined NLP, computer vision, and cultural heritage.

**Challenges:**
- Less training data available (digitized Tantric manuscripts are scarce)
- Low institutional priority for indigenous cultural preservation
- National apathy toward digital heritage

**Opportunity:** Available monographs can serve as seed training data for NLP models and OCR systems. Even a small corpus with transfer learning can be meaningful.

The Nepali note in my journal — *"मनमा भए जन्मा हुनेछ"* (If it exists in the mind, it will be born) — felt like the right motto for this work.

**Rouse, Rise & Run.**


---

### Session 6: From Pixels to Properties — Siman Giri

**Affiliation:** MBUST, Digital Technology Program (PhD Student, Embodied AI, Advisor: Dr. Suresh Manandhar)

This was the session I had the most direct hands-on engagement with, because it ended with a live coding workshop that produced real model results.

#### Why CNNs Still Matter in the Era of Foundation Models

Siman opened with a question that many participants were probably already thinking: *"In the era of GPT-4, SAM, DINO, and billion-parameter foundation models, why are we learning a simple CNN from scratch?"*

His answer, backed by recent research:

> Simple CNNs consistently outperform specialized foundation models across genomics, satellite, and time-series tasks *(Gupta et al., NeurIPS 2025)*. For materials modeling, minimalist approaches predict complex behaviors "qualitatively and quasi-quantitatively correct" *(Robredo-Magro et al., 2025)*.

The point: foundation models are powerful, but they are not replacements for good scientific modeling. CNNs remain the workhorse of scientific image analysis precisely because they are interpretable, trainable on small datasets, and their feature maps can be visualized.

#### The Learning Framework: ERM

The session formalized training as an optimization problem using **Empirical Risk Minimization (ERM)**:

```
min_θ (1/N) Σᵢ L(f_θ(xᵢ), yᵢ)
```

Where:
- `θ` = model parameters (weights and biases)
- `N` = number of training samples
- `L` = loss function
- `f_θ(xᵢ)` = model prediction
- `yᵢ` = true label

The optimization algorithm used to minimize this: **Gradient Descent**, specifically Adam in practice.

**Gradient descent update rule:**

```
w_new := w_old - α × (∂E/∂w)
```

Where `α` is the learning rate and `∂E/∂w` is the partial derivative of the loss with respect to the weight.

#### Supervised Learning Formalism

Training data comes in labeled pairs: `D = {(x₁, y₁), ..., (xₙ, yₙ)} ⊆ ℝᵈ × C`

- If `C = ℝ` → **Regression** (predicting a number, e.g., bandgap energy)
- If `C = {0, 1, ..., K}` → **Classification** (predicting a category, e.g., what phase is this?)

#### CNN Architecture: INPUT → Conv → Activation → Pooling → FCN

A typical CNN inspired by the human visual cortex:

```mermaid
graph LR
    A[Input Image\n28×28×1] --> B[Conv Layer 1\n+ ReLU\nEdges]
    B --> C[MaxPool\n÷2 spatial]
    C --> D[Conv Layer 2\n+ ReLU\nPatterns]
    D --> E[MaxPool\n÷2 spatial]
    E --> F[Flatten]
    F --> G[Dense 128\n+ ReLU\n+ Dropout 0.5]
    G --> H[Dense 4\nSoftmax\nClass probs]
```

**Convolution operation:** A filter (kernel) slides across the input image, computing a dot product at each position. This produces a **feature map** — a compressed representation of where that pattern appears.

**Why depth matters:** Each layer builds on the previous one:
- Layer 1: edges, dark spots, basic textures
- Layer 2: grain boundaries, texture patterns
- Layer 3+: phase-specific spatial relationships

**Pooling:** MaxPool2d takes the maximum value in each 2×2 region. This reduces spatial dimensions while preserving the most prominent features, and adds translation invariance.

**Softmax output:** For 4-class classification (Pearlite, Martensite, Austenite, Ferrite), the output layer has 4 neurons. Softmax converts raw logits to probabilities summing to 1.

**Cross-entropy loss:** The loss function for multiclass classification:

```
L(W, b) = -(1/n) Σᵢ Σₖ yᵢₖ log(ŷᵢₖ)
```

Where `yᵢₖ` is 1 if sample i belongs to class k (one-hot encoded), 0 otherwise.

**Backpropagation:** For the output layer: `δˡ = ∂L/∂Zˡ = ŷ - y`. For hidden layers, the chain rule propagates gradients backward through the network, updating weights and biases at each layer.

---

### Session 6 (Hands-On): Microstructure Phase Classification with CNN

This is where the theory became real code. The task was building a CNN to classify steel microstructure images into four phases: **Pearlite, Martensite, Austenite, Ferrite**.

#### What Are Microstructure Phases?

When you look at a piece of steel under a microscope, you don't see a uniform surface. You see distinct crystalline regions, each with different atomic arrangements and therefore different mechanical properties. Think of it like a cake: the chocolate chips, the flour matrix, and the sugar crystals each behave differently, but together they determine the cake's texture.

| Phase | Characteristics | Properties |
|-------|-----------------|------------|
| **Pearlite** | Alternating layers of ferrite and cementite | Moderate hardness and ductility |
| **Martensite** | Body-centered tetragonal; needle-like | Very hard, brittle |
| **Austenite** | Face-centered cubic | Ductile, non-magnetic |
| **Ferrite** | Body-centered cubic, soft matrix | Soft, ductile, magnetic |

#### Setup

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt

# PyTorch version: 2.11.0+cpu
# NumPy version: 2.0.2
```

#### Data Generation (Synthetic Microstructures)

The workshop generated synthetic 28×28 grayscale images with physics-inspired patterns for each phase:

```python
images, labels = generate_microstructure_data(num_samples=2000, img_size=28)
# 2000 images, 4 classes (500 per class), balanced dataset
```

The data pipeline follows the recommended structure:

```
datasets/
├── train/     ← 70-80% of data
│   ├── pearlite/
│   ├── martensite/
│   ├── austenite/
│   └── ferrite/
├── val/       ← 10-15%
└── test/      ← 10-15% (never seen during training)
```

**DataLoaders** handle batching, shuffling, parallel loading, and streaming:

```python
train_loader, val_loader, test_loader = create_data_loaders(
    images, labels, batch_size=32, test_split=0.2
)
```

Key DataLoader behaviors:
- **Batching** — groups 32 images per batch for efficient GPU processing
- **Shuffling** — randomizes order each epoch to prevent learning sequence artifacts
- **Parallel loading** — multiple CPU workers pre-fetch data while GPU trains

#### CNN Architecture: `MicrostructureCNN`

```python
class MicrostructureCNN(nn.Module):
    def __init__(self, input_channels=1, num_classes=4):
        super(MicrostructureCNN, self).__init__()

        self.features = nn.Sequential(
            # Block 1: Edge detection (28×28 → 14×14)
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            # Block 2: Pattern composition (14×14 → 7×7)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),               # 64 × 7 × 7 = 3136 features
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),            # prevents overfitting
            nn.Linear(128, num_classes) # 4 output logits
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
```

The model summary shows:
- `Conv2d(1, 32, 3×3)` → 32 filters learning edge-like features
- `Conv2d(32, 64, 3×3)` → 64 filters learning composed patterns
- `Linear(3136, 128)` → dense hidden layer
- `Dropout(0.5)` → randomly zeros 50% of neurons during training to prevent memorization
- `Linear(128, 4)` → final output for 4 classes

#### Training

```python
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = MicrostructureCNN(input_channels=1, num_classes=4)
trained_model, history = train_model(
    model, train_loader, val_loader,
    epochs=20, lr=0.001, device=device
)
```

**Actual training results (CPU, 20 epochs):**

| Epoch | Train Loss | Val Loss | Train Acc | Val Acc |
|-------|-----------|----------|-----------|---------|
| 1 | 0.9096 | 0.1757 | 63.50% | 98.00% |
| 2 | 0.1192 | 0.0131 | 96.88% | 100.00% |
| 3 | 0.0215 | 0.0017 | 99.81% | 100.00% |
| 5 | 0.0061 | 0.0003 | 100.00% | 100.00% |

The validation accuracy reached **100%** by epoch 2 and held there. The loss dropped to near zero by epoch 5. This rapid convergence makes sense for synthetic data with clean class boundaries — but in real microscopy data, convergence will be slower and noisier.

#### Test Set Results

```
PER-CLASS ACCURACY (Test Set)
Pearlite   :  45/50 (90.0%)
Martensite :  50/50 (100.0%)
Austenite  :  50/50 (100.0%)
Ferrite    :  50/50 (100.0%)
```

Overall accuracy: 97.5%. Pearlite had 5 misclassifications — likely because its layered structure (alternating ferrite and cementite bands) creates ambiguous pixel patterns that the network occasionally confuses with other phases.

#### What the CNN "Sees": Hierarchical Feature Learning

The feature map visualization showed:
- **Conv Layer 1 (shallow):** Primitive edges, stripes, basic textures — detecting grain boundaries and lamellar patterns
- **Conv Layer 2 (medium):** Composed patterns — needle arrangements in martensite, blob clusters in austenite
- **Deeper layers:** Phase-specific spatial relationships — the full morphology that identifies a phase

This is exactly how a metallurgist builds understanding: individual grains → grain boundaries → phase identification. The CNN learns the same hierarchy automatically.

---

### Session 7: NAMD Molecular Dynamics — Dhulan Powrel Sir

This session introduced the standard workflow for **molecular dynamics (MD) simulations** in computational biophysics and materials science.

#### The Workflow

```mermaid
graph LR
    A[PDB file\nrcsb.org] --> B[CHARMM-GUI\nSystem setup]
    B --> C[NAMD\nMD Simulation]
    C --> D[VMD\nVisualization]
    D --> E[H-Bond Analysis\nSASA Analysis]
```

**Key tools:**

| Tool | Purpose |
|------|---------|
| rcsb.org | Download molecular structure files (.pdb format) |
| CHARMM-GUI | Web-based tool to solvate, ionize, and parameterize systems for simulation |
| NAMD | High-performance MD simulation engine (runs on HPC + GPU) |
| VMD | Visual Molecular Dynamics — trajectory visualization and analysis |

**Two key post-simulation analyses mentioned:**

- **H-Bond analysis** — tracks hydrogen bonds throughout the simulation trajectory; tells you about structural stability and binding interactions
- **SASA (Solvent Accessible Surface Area)** — measures what fraction of a molecule's surface is exposed to solvent; key for understanding protein folding and ligand binding

VMD and NAMD installation guide on Ubuntu is available on Poshan Shrestha's WordPress blog.

I need to message the presenter to get the practice slides for H-Bond and SASA analysis.

---

### Session 8: HPC System Monitoring and Failure Prediction — Cheetra Bdr. Chhetri

**Problem:** Traditional HPC monitoring is **reactive** — you find out a node failed when your jobs crash. Deep learning enables **predictive** monitoring — detecting anomalies hours before failure.

#### Data Streams Monitored

- **CPU utilization** — sustained high load can precede thermal or power failures
- **Memory usage** — gradual leaks that eventually cause OOM kills
- **Network traffic** — interconnect degradation patterns before total failure

#### Deep Learning Models for Anomaly Detection

| Model | Why It Works Here |
|-------|------------------|
| ANN | Baseline; maps monitoring metrics to failure probability |
| CNN | Treats time-series as image; detects local temporal patterns |
| LSTM | Captures long-range temporal dependencies (gradual degradation over hours) |
| GRU | Lighter LSTM alternative with comparable performance |
| **Autoencoder** | Trains on normal behavior only; flags high reconstruction error as anomaly |

The autoencoder approach is particularly elegant for this use case. You train only on data from healthy nodes. At inference, a node operating abnormally will produce a high reconstruction error — the model "doesn't recognize" its behavior as normal. This is unsupervised anomaly detection.

I want to email Cheetra sir for the slides.

---



### Session 9: AI, ML, DL Foundations and Data Preprocessing — Arjun Sir

#### The Hierarchy

```
Artificial Intelligence
    └── Machine Learning
            └── Deep Learning
```

ML learns from data. DL is a subset of ML that uses ANNs with multiple layers. The key performance graph:

```
Performance
    |              DL ↗
    |           ↗
    |      ↗ ML (plateaus)
    |   ↗___/
    |__________________________
           Amount of Data
```

DL keeps improving with more data. Classical ML hits a ceiling.

#### The Linear Model Foundation

```python
z = a₀ + a₁x₁ + a₂x₂ + a₃x₃ + a₄x₄ + a₅x₅
y = 1 / (1 + e^(-z))    # Sigmoid activation
```

This is the foundation. Stack many such transformations with nonlinear activations, and you get a deep network.

#### Data Preprocessing Pipeline

```mermaid
graph TD
    A[Raw Data] --> B[Handle Missing Values]
    B --> C[Remove Duplicates]
    C --> D[Remove Unnecessary Features]
    D --> E[Handle Inconsistencies]
    E --> F[Encode Categoricals]
    F --> G[Normalize / Standardize]
    G --> H[Clean Data - Ready for Model]
```

**Normalization formulas:**

```python
# Standard Scaler (Z-score) — mean=0, std=1
z = (x - μ) / σ

# MinMax Scaler — range [0, 1]
X_normalized = (x - x_min) / (x_max - x_min)
```

**When to use which:**
- Standard Scaler when your data is roughly Gaussian and you care about outlier influence
- MinMax when you want bounded [0,1] output, e.g., for image pixel values or neural network inputs

#### DL/ML Major Tasks

| Task | Output Type | Materials Example |
|------|-------------|-------------------|
| Regression | Continuous number | Predict bandgap from crystal structure |
| Classification | Discrete category | What phase is this microstructure? |
| Clustering | Groups (unsupervised) | Group alloys by similar properties |

---

### Hands-On Practice: NumPy and Pandas Workshops

Alongside the sessions, we ran Python workshops on Colab. Here is what I practiced and the key patterns I want to remember.

#### NumPy: The Foundation of Everything

```python
import numpy as np  # version: 2.0.2

# The three fundamental structures
v = np.array([1, 2, 3])           # vector — shape (3,)
m = np.array([[1,2,3],[4,5,6]])   # matrix — shape (2,3)
t = np.array([[[1,2],[3,4]],[[5,6],[7,8]]])  # tensor — shape (2,2,2)

print("v shape:", v.shape, "ndim:", v.ndim, "dtype:", v.dtype)
# v shape: (3,) ndim: 1 dtype: int64
# m shape: (2, 3) ndim: 2 dtype: int64
# t shape: (2, 2, 2) ndim: 3 dtype: int64
```

**Array creation patterns for ML:**

```python
np.zeros((3, 4))         # initialize weight matrices
np.ones((3, 4))          # bias initialization
np.arange(0, 10, 2)      # [0, 2, 4, 6, 8]
np.linspace(0, 1, 11)    # evenly spaced learning rate schedules

np.random.seed(42)
np.random.randint(10, size=(3,4))  # random integers
np.random.random((3, 4))           # uniform [0, 1)
np.random.randn(3, 4)              # standard normal (weight initialization)
```

**Indexing and slicing:**

```python
m = np.array([[1,2,3,4],[5,6,7,8],[9,10,11,12]])

m[0]        # first row:    [1 2 3 4]
m[:, 1]     # second column: [2 6 10]
m[1, 2]     # element:       7
m[:2, 1:3]  # sub-matrix:    [[2 3],[6 7]]

# Boolean indexing — used constantly in preprocessing
data = np.array([3,-1,5,6,5,8,10,-26])
data[data > 0]   # → [3 5 6 5 8 10]
```

**Broadcasting — why it matters:**

```python
X = np.array([[1., 2., 3.],
              [4., 5., 6.],
              [7., 8., 9.]])

col_means = X.mean(axis=0)     # shape (3,)
X_centered = X - col_means     # (3,3) - (3,) → (3,3) — broadcast!
```

Broadcasting lets you subtract the column mean from every row without writing a loop. This is feature normalization in one line.

**The dot product is the neural network:**

```python
# Simulating one linear layer: 4 samples, 3 features → 2 outputs
X = np.random.randn(4, 3)   # (4, 3)
W = np.random.randn(3, 2)   # (3, 2)
b = np.zeros(2)

output = X @ W + b           # (4, 3) @ (3, 2) → (4, 2)
```

Every fully-connected layer is exactly this: `output = input @ weights + bias`.

#### Pandas: Data Tables for ML

```python
import pandas as pd  # version: 2.2.2

# What I actually built in the workshop
data = {
    "age":      [25, 21, 22, 90],
    "salary":   [5000, 2540, 35220, 2541],
    "dept":     ["Physics", "IT", "Astro", "Climate"],
    "promoted": [False, True, True, False]
}
df = pd.DataFrame(data)
df.head()
```

Output:

```
   age  salary     dept  promoted
0   25    5000  Physics     False
1   21    2540       IT      True
2   22   35220    Astro      True
3   90    2541  Climate     False
```

We also used `google.colab.sheets.InteractiveSheet(df=df)` to view the DataFrame as an interactive Google Spreadsheet directly in Colab — a small but genuinely useful trick for quick data inspection during workshops.

---

## Tools and Technologies Summary

| Tool | Version | What I Used It For |
|------|---------|-------------------|
| CUDA / nvcc | 12.8 | Compiled and ran kernel on T4 GPU |
| `nvidia-smi` | — | Checked GPU specs |
| PyTorch | 2.11.0 | Built and trained CNN for microstructure classification |
| NumPy | 2.0.2 | Array operations, linear algebra practice |
| Pandas | 2.2.2 | DataFrame creation and inspection |
| Google Colab | — | Cloud GPU access (T4 runtime) |
| NAMD | — | MD simulation (demonstrated) |
| VMD | — | MD trajectory visualization |
| CHARMM-GUI | — | System setup for MD |
| rcsb.org | — | PDB structure download |

---

## Personal Reflections

**On the CUDA session:** Writing `hello<<<2,5>>>()` and watching 10 threads print simultaneously was the moment the abstraction became real. I've used PyTorch for months, knowing it runs on GPUs, but today I understood *what actually happens underneath* — the host/device model, the kernel launch, why `.cu` files are distinct. It changes how I think about profiling and optimization.

**On the CNN workshop:** The model reaching 100% validation accuracy by epoch 2 was initially exciting, then immediately suspicious. Is this overfitting? Is the synthetic data too clean? The 90% accuracy on Pearlite in the test set (vs 100% on others) is the more honest number. Real microscopy data will be far harder — variable imaging conditions, sample preparation artifacts, ambiguous phase boundaries. The architecture is correct, but I need to test it on real data.

**On Prof. Adhikari's talk:** Nepali Kagaj being studied for bone tissue engineering, Araniko's hydraulic engineering, SAP from Pakuri worth more than Nepal's GDP — these aren't peripheral facts. They are a map of where Nepali materials science could go. Nobody is mining this territory seriously. I keep thinking about how to connect this to environmental sensing work.

**On the Tantrism session:** "National apathy" is an exact diagnosis. There is an enormous corpus of indigenous Nepali knowledge — Tantric, medical, astronomical, architectural — that is vulnerable and underdigitized. The tools we're learning this week could contribute to preserving it. The barrier isn't technical.

**On NumPy:** Broadcasting finally clicked for me during the feature normalization example. I understood the rule before, but seeing `(3,3) - (3,)` broadcast to `(3,3)` as the actual operation that standardizes a dataset made it concrete. The dot product as the fundamental operation of neural networks also solidified — every layer is `X @ W + b`.

---

## Challenges and Questions

- The CUDA code produced no output with `<<<20, 5000>>>` — the printf buffer saturated. Is there a way to capture output from that many threads reliably? I think `cudaDeviceSynchronize()` + flushing stdout might help.
- The CNN reached 100% on synthetic data quickly. What changes when I run this on real EBSD or SEM micrographs with class imbalance and noise?
- How exactly does CHARMM-GUI generate force field parameters? I understand it uses CHARMM force fields, but the parameterization workflow for non-standard molecules is still fuzzy.
- For the autoencoder-based HPC anomaly detection: how do you set the reconstruction error threshold in practice? Statistical approach (e.g., 3σ above training mean), or learned from labeled anomaly examples?
- Follow-up tasks: email Cheetra sir for HPC failure prediction slides. Email NAMD session presenter for H-Bond/SASA practice materials.

---

## Key Takeaways

1. CUDA files end in `.cu`, compiled with `nvcc -arch=sm_XX`. Kernel syntax is `function<<<blocks, threads>>>(args)`.
2. `module purge` before loading modules on HPC clusters. Always start clean.
3. Perovskites and complex oxides are the research frontier for functional ceramics in 5G/energy applications.
4. TDDFT extends ground-state DFT to time-dependent (excited state) properties — essential for optical and photochemical calculations.
5. Symmetry breaking is what makes materials functional: ferroelectrics, magnetics, and superconductors all arise from specific broken symmetries.
6. Nepal's traditional materials (Lokta paper, Pakuri SAP, Doko) are genuine, under-researched frontiers.
7. NAMD + CHARMM-GUI + VMD is the standard MD workflow. H-Bond and SASA are the two key analyses.
8. CNNs learn hierarchical features: edges → patterns → phase identity. This mirrors how a metallurgist thinks.
9. Cross-entropy loss + Adam optimizer is the standard recipe for image classification in PyTorch.
10. Dropout (0.5) in training prevents overfitting by randomly zeroing half the neurons each forward pass.
11. Always preprocess: normalize, encode categoricals, handle missing values. Garbage in, garbage out.
12. NumPy broadcasting makes feature normalization a one-liner. The dot product `X @ W + b` is literally a neural network layer.

---

## Important Commands and Code Reference

```bash
# CUDA setup and verification
!nvcc --version
!nvidia-smi
!pip install nvcc4jupyter

# Compile and run CUDA program
!nvcc -arch=sm_75 hello.cu -o hello
!./hello

# HPC environment management
module purge
module load cuda/12.8 python/3.10
```

```python
# PyTorch CNN training loop skeleton
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = MicrostructureCNN(input_channels=1, num_classes=4).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

for epoch in range(epochs):
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
```

```python
# NumPy patterns for ML
X_norm = (X - X.mean(axis=0)) / X.std(axis=0)   # standardization
X_minmax = (X - X.min()) / (X.max() - X.min())    # min-max scaling
output = X @ W + b                                  # linear layer
```

---

## Further Reading and Resources

- [CUDA C Programming Guide — NVIDIA](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [PyTorch CNN Tutorial](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)
- [NAMD User's Guide](https://www.ks.uiuc.edu/Research/namd/current/ug/)
- [VMD Tutorials — UIUC](https://www.ks.uiuc.edu/Training/Tutorials/vmd/tutorial-html/)
- [CHARMM-GUI](https://www.charmm-gui.org/)
- [RCSB Protein Data Bank](https://www.rcsb.org/)
- Poshan Shrestha's WordPress — VMD and NAMD installation on Ubuntu
- Siman Giri's slides — *"From Pixels to Properties: Bridging Materials Informatics with Deep Learning"*, MBUST
- Gupta et al. (NeurIPS 2025) — Specialized Foundation Models Struggle to Beat Traditional Supervised Learning Baselines

---

## Summary

Day 2 of DLMS-2026 moved across four distinct domains: GPU parallel computing (CUDA), functional materials science (ceramics, polymers, MOFs, quantum simulations), and deep learning foundations with hands-on Python practice. The computational thread running through everything is that modern materials science is inseparable from serious computing — whether running DFT on a 3,224-core HPC cluster, classifying microstructure phases with CNNs, or predicting HPC node failures with LSTMs. The most unexpected highlight was Prof. Adhikari's talk, which made clear that some of the most interesting materials science opportunities are right here in Nepal's traditional knowledge — and that connecting this to the computational tools we're learning is not a distant aspiration, it's an actionable research direction.

---

*Day 2 notes compiled by Nabin Pandey | DLMS-2026 | Butwal, Nepal*
*Repository: [github.com/nabinpandey16](https://github.com/nabinpandey16)*
