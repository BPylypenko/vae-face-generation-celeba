# β-VAE for CelebA Face Generation: Technical Report

**Project:** Variational Autoencoder for 64×64 Face Generation  
**Framework:** PyTorch  
**Date:** December 2025

---

## 1. Dataset & Preprocessing

**Dataset:** [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) (202,599 celebrity face images)

- **Training set:** 162,770 images
- **Validation set:** 19,867 images
- **Test set:** 19,962 images

**Preprocessing Pipeline:**

```python
1. CenterCrop(178)              # Focus on face region
2. Resize(64)                   # Downscale to 64×64
3. RandomHorizontalFlip(p=0.5)  # Data augmentation (train only)
4. ToTensor()                   # Convert to [0,1]
5. Normalize(mean=0.5, std=0.5) # Scale to [-1,1]
```

**Rationale:** Center cropping removes background clutter; normalization to [-1,1] matches Tanh decoder output.

---

## 2. Architecture Summary

**Model:** Convolutional β-VAE with symmetric encoder-decoder

![VAE Architecture](artifacts/images/architecture/VAE_architecture.png)

**Total Parameters:** 4,530,371 (~4.5M)

**Key Design Choices:**

- Latent dimension z=256 for rich representation capacity
- All convolutions use kernel=4, stride=2 for clean 2× downsampling/upsampling
- ReLU activations (computational efficiency + no vanishing gradients)
- Tanh output to match [-1,1] normalized inputs

---

## 3. Loss Design

**Objective:** Evidence Lower Bound (ELBO) with β-weighting

```
L = L_recon + β × L_KL
```

**Components:**

1. **Reconstruction Loss (L_recon):** MSE between input and reconstruction
   - `L_recon = ||x - x̂||²`
   - Measures pixel-wise fidelity
2. **KL Divergence (L_KL):** Regularization term

   - `L_KL = -0.5 × Σ(1 + log σ² - μ² - σ²)`
   - Pushes latent distribution toward N(0,I)

3. **β-weighting:** β = 2
   - Stronger regularization → better latent structure & disentanglement
   - Trade-off: Slightly blurrier reconstructions vs. better sampling

**Rationale:**

- **MSE loss:** Simple, stable training; downside → encourages averaging (blurring)
- **β > 1:** Improves latent space quality for generation at cost of reconstruction sharpness
- Alternative considered: Perceptual loss (not implemented due to time constraints)

**Optimizer:** Adam (lr=1e-3, default betas)  
**Training:** 10 epochs, batch size 128

---

## 4. Results & Metrics

**Final Performance (Epoch 10, Validation Set):**
| Metric | Value (per sample) | Notes |
|--------|-------------------|-------|
| Total Loss | 554.72 | ELBO objective |
| Reconstruction Loss | 358.10 | MSE |
| KL Divergence | 98.31 | Regularization term |

**Training Curves:**

![Training Loss Curves](artifacts/images/training/vae_train_curves_BS128_EP10_LD256_B2.png)

**Observations:**

- Reconstruction loss: ~0.029 per pixel (normalized scale) ← good fidelity
- KL divergence stabilized ~95-98 across epochs ← healthy posterior
- No mode collapse or posterior collapse observed

### Visual Results

#### Reconstructions (Original vs. VAE Output) (top 16 images – Original, bottom 16 – Reconstructed)

![Reconstructions](artifacts/images/training/vae_epoch_10_reconstructions.png)

**Reconstruction Quality:**

- ✓ Accurate face structure, skin tone, overall pose
- ✓ Preserves gender, approximate age, rough hairstyle
- ✗ Fine details smoothed (hair strands, wrinkles, texture)
- ✗ Accessories sometimes lost or blurred (glasses, earrings)

#### Random Samples from Latent Space

![Generated Samples](artifacts/images/training/vae_epoch_10_samples.png)

**Generation Quality:**

- ✓ Faces are realistic and diverse
- ✓ No obvious artifacts or mode collapse
- ✗ Slightly blurry compared to real images
- ✗ Generated samples lack high-frequency details

### Failure Analysis (20 worst samples)

**Common failure modes:**

1. **Complex backgrounds** (helmets, hats, sports gear) → high recon loss
2. **Occlusions** (hands, hair covering face) → detail loss
3. **Unusual lighting** (extreme shadows, overexposure) → color distortion
4. **Non-frontal poses** (profile views, extreme angles) → shape errors
5. **Accessories** (sunglasses, headphones) → artifact generation

**Quantitative differences (worst vs. best samples):**

- Brightness: +22% higher in failures
- Contrast: +11% higher in failures
- Edge intensity: +74% higher in failures
- → Model struggles with high-frequency, high-contrast images

#### Worst Reconstruction Examples

![Worst Reconstructions](artifacts/failure_gallery/worst_reconstruction_examples.png)

#### Bad Generations (Lowest Quality)

![Bad Generations](artifacts/failure_gallery/lowest_quality_scores.png)

The failure gallery shows the 20 worst reconstructions with complex backgrounds, occlusions, and unusual poses. See saved examples in:

- `artifacts/failure_gallery/` - Original and reconstructed pairs + 20 lowest quality generated samples

**Example worst cases:**

- Rank 1: Sample 3571 (Recon Loss: 0.14) - Checkered background pattern
- Rank 2: Sample 3514 (Recon Loss: 0.12) - Cycling helmet with motion blur
- Rank 3: Sample 657 (Recon Loss: 0.12, KL: 214.79) - Complex red background with black and white stripes

---

## 5. Issues & Fixes

### Issue 1: Blurry Reconstructions

**Problem:** MSE loss averages over probable outputs  
**Root cause:** Multiple plausible textures → model averages them  
**Mitigation:** Accepted as MSE limitation

### Issue 2: Slow Convergence

**Problem:** 50 epochs planned, but diminishing returns after epoch 8  
**Fix:** Early stopping at epoch 10; loss plateaued

**Debugging Workflow:**

1. Monitored KL divergence closely
2. Visualized reconstructions every epoch to catch degradation
3. Generated samples from fixed z to track decoder progress
4. Loss curve analysis revealed stable convergence

---

## 6. Next Steps: Improving Sharpness & Diversity

**1. Better Reconstruction Loss**

- **Perceptual Loss (VGG-based):** Capture semantic similarity vs. pixel-wise MSE
- **Multi-scale Loss:** Combine losses at multiple resolutions
- **Expected gain:** sharper reconstructions

**2. Adversarial Training**

- Add discriminator network (PatchGAN or StyleGAN-D)
- Combine VAE + GAN → VAE/GAN hybrid
- **Expected gain:** Sharper textures, better high-frequency details

**3. Latent Space Optimization**

- Increase latent dim to 512 (double capacity)
- Try hierarchical VAE (multiple latent scales)
- **Expected gain:** Better capture of fine details, improved diversity

**4. Architecture Upgrades**

- Add skip connections (encoder, decoder separately)
- Use attention mechanisms in decoder
- **Expected gain:** better reconstruction quality

**5. Advanced VAE Variants**

- VQ-VAE (discrete latent codes)
- Adversarial Autoencoders (AAE)
- Normalizing Flows for more flexible posterior
- **Expected gain:** Sharper samples, better mode coverage

**6. Training Improvements**

- Augmentation: ColorJitter, rotation, cutout
- **Expected gain:** better generalization

### Diversity Improvements

**7. Conditional VAE**

- Condition on attributes (hair color, gender, age, glasses)
- Enables controlled generation
- **Expected gain:** Explicit diversity control

### Evaluation Enhancements

**8. Quantitative Metrics**

- FID (Fréchet Inception Distance) for generation quality
- LPIPS (Learned Perceptual Image Patch Similarity) for reconstructions
- **Expected gain:** Objective benchmarking

---

## Summary

This β-VAE implementation achieves **solid baseline performance** on 64×64 CelebA faces with 4.5M parameters. The model successfully learns a meaningful 256-dimensional latent space, produces diverse face generations, and maintains stable training dynamics.

**Strengths:**
✓ Clean, reproducible codebase  
✓ Stable training (no collapse)  
✓ Good latent structure (β=2)  
✓ Reasonable reconstruction quality

**Limitations:**
✗ Blurry reconstructions (MSE loss)  
✗ Missing fine details (hair, textures)  
✗ Struggles with complex scenes

**Priority next step:** Implement perceptual loss + adversarial training for immediate sharpness gains.

---

**Code Repository Structure:**

```
├── model.py          # VAE architecture
├── train.py          # Training loop
├── evaluate.py       # Evaluation & visualization
├── utils.py          # Data loading & helpers
├── config.yaml       # Hyperparameters
└── artifacts/
    ├── checkpoints/
    ├── images/
    └── failure_gallery/
```

**Best Checkpoint:** `vae_epoch_10_train-555.64-363.87-95.89_val-554.64-358.01-98.31.pth`
