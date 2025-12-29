"""
VAE Evaluation Script
Evaluates trained VAE models, produces metrics and generates image grids.
"""

import argparse
from pathlib import Path
from typing import Tuple, Dict

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from model import ConvVAE
from utils import seed_worker, set_seed, get_celeba_transforms, get_celeba_loader
from types import SimpleNamespace


def get_val_loader(
    data_root: str = "./data",
    batch_size: int = 128,
    num_workers: int = 0,
    seed: int = 42
) -> DataLoader:
    """Creates validation data loader using shared utility function."""
    # Create a minimal config object for get_celeba_loader
    config = SimpleNamespace(
        experiment=SimpleNamespace(seed=seed),
        data=SimpleNamespace(
            batch_size=batch_size,
            num_workers=num_workers,
            root=data_root
        )
    )
    
    transform = get_celeba_transforms(img_size=64, is_train=False)
    return get_celeba_loader(config, "valid", transform, seed_worker)


def load_checkpoint(checkpoint_path: str, device: torch.device) -> Tuple[ConvVAE, Dict]:
    """
    Loads model checkpoint.
    
    Args:
        checkpoint_path (str): Path to checkpoint file.
        device (torch.device): Device to load model on.
    
    Returns:
        Tuple[ConvVAE, Dict]: Loaded model and checkpoint metadata.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extract model parameters
    beta = checkpoint.get('beta', 1)
    
    # Infer latent_dim from state dict
    latent_dim = checkpoint['model_state_dict']['encoder.fc_mu.weight'].shape[0]
    
    # Initialize and load model
    model = ConvVAE(latent_dim=latent_dim, beta=beta).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, checkpoint


def evaluate_metrics(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device
) -> Dict[str, float]:
    """
    Computes evaluation metrics on validation set.
    
    Args:
        model (nn.Module): VAE model.
        val_loader (DataLoader): Validation data loader.
        device (torch.device): Device to evaluate on.
    
    Returns:
        Dict[str, float]: Dictionary containing metrics.
    """
    model.eval()
    
    total_loss = 0.0
    recon_loss = 0.0
    kl_loss = 0.0
    num_samples = 0
    
    with torch.no_grad():
        for x, _ in tqdm(val_loader, desc="Evaluating", leave=False):
            x = x.to(device)
            batch_size = x.size(0)
            
            # Forward pass
            x_hat, mu, logvar = model(x)
            loss, recon, kl = model.elbo_loss_function(x_hat, x, mu, logvar)
            
            # Accumulate
            total_loss += loss.item()
            recon_loss += recon.item()
            kl_loss += kl.item()
            num_samples += batch_size
    
    # Average per sample
    metrics = {
        "total_loss": total_loss / num_samples,
        "recon_loss": recon_loss / num_samples,
        "kl_loss": kl_loss / num_samples,
        "num_samples": num_samples
    }
    
    return metrics


def generate_reconstruction_grid(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    num_images: int = 16,
    save_path: str = None
) -> torch.Tensor:
    """
    Generates grid of original vs reconstructed images.
    
    Args:
        model (nn.Module): VAE model.
        val_loader (DataLoader): Validation data loader.
        device (torch.device): Device to generate on.
        num_images (int): Number of images to show.
        save_path (str, optional): Path to save the grid.
    
    Returns:
        torch.Tensor: Image grid tensor.
    """
    model.eval()
    
    # Get random images from validation set
    indices = torch.randperm(len(val_loader.dataset))[:num_images]
    images = torch.stack([val_loader.dataset[i][0] for i in indices]).to(device)
    
    # Get reconstructions
    with torch.no_grad():
        recon, _, _ = model(images)
    
    # Create comparison grid (original on top, reconstruction on bottom)
    comparison = torch.cat([images, recon])
    grid = make_grid(comparison, nrow=8, normalize=True, value_range=(-1, 1))
    
    # Save if path provided
    if save_path:
        save_image(comparison, save_path, nrow=8, normalize=True, value_range=(-1, 1))
        print(f"Reconstruction grid saved: {save_path}")
    
    return grid


def generate_samples_grid(
    model: nn.Module,
    device: torch.device,
    num_samples: int = 64,
    save_path: str = None
) -> torch.Tensor:
    """
    Generates grid of new samples from latent space.
    
    Args:
        model (nn.Module): VAE model.
        device (torch.device): Device to generate on.
        num_samples (int): Number of samples to generate.
        save_path (str, optional): Path to save the grid.
    
    Returns:
        torch.Tensor: Image grid tensor.
    """
    model.eval()
    
    # Sample from standard normal distribution
    with torch.no_grad():
        z = torch.randn(num_samples, model.latent_dim).to(device)
        samples = model.decoder(z)
    
    # Create grid
    grid = make_grid(samples, nrow=8, normalize=True, value_range=(-1, 1))
    
    # Save if path provided
    if save_path:
        save_image(samples, save_path, nrow=8, normalize=True, value_range=(-1, 1))
        print(f"Samples grid saved: {save_path}")
    
    return grid


def visualize_grids(
    recon_grid: torch.Tensor,
    samples_grid: torch.Tensor,
    save_path: str = None
):
    """
    Displays reconstruction and sample grids vertically stacked.
    
    Args:
        recon_grid (torch.Tensor): Reconstruction comparison grid.
        samples_grid (torch.Tensor): Generated samples grid.
        save_path (str, optional): Path to save the figure.
    """
    # Create figure with 2 rows, adjusting height ratios based on grid shapes
    # Reconstruction grid is wide (2 rows x many columns)
    # Samples grid is more square (typically 8x8)
    fig, axes = plt.subplots(2, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [1, 2]})
    
    # Reconstruction grid (top)
    axes[0].imshow(recon_grid.permute(1, 2, 0).cpu())
    axes[0].set_title("Original (Top Row) vs Reconstructed (Bottom Row)", fontsize=16, pad=10)
    axes[0].axis('off')
    
    # Samples grid (bottom)
    axes[1].imshow(samples_grid.permute(1, 2, 0).cpu())
    axes[1].set_title("Generated Samples from Latent Space", fontsize=16, pad=10)
    axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved: {save_path}")
    
    plt.show()


def evaluate_model(
    checkpoint_path: str,
    data_root: str = "./data",
    output_dir: str = "./evaluation_results",
    num_recon_images: int = 16,
    num_samples: int = 64,
    batch_size: int = 128,
    num_workers: int = 0,
    seed: int = 42,
    device: str = None
):
    """
    Main evaluation function.
    
    Args:
        checkpoint_path (str): Path to model checkpoint.
        data_root (str): Root directory for dataset.
        output_dir (str): Directory to save evaluation results.
        num_recon_images (int): Number of images for reconstruction grid.
        num_samples (int): Number of samples to generate.
        batch_size (int): Batch size for evaluation.
        num_workers (int): Number of data loader workers.
        seed (int): Random seed.
        device (str): Device to use ('cuda' or 'cpu').
    """
    # Setup
    set_seed(seed)
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    
    print(f"Using device: {device}")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Extract checkpoint name for file naming
    ckpt_name = Path(checkpoint_path).stem
    
    # Load model
    print(f"\nLoading checkpoint: {checkpoint_path}")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    print(f"Model loaded - Latent Dim: {model.latent_dim}, Beta: {model.beta}")
    if 'epoch' in checkpoint:
        print(f"Checkpoint epoch: {checkpoint['epoch']}")
    
    # Load validation data
    print("\nLoading validation dataset...")
    val_loader = get_val_loader(data_root, batch_size, num_workers, seed)
    print(f"Validation set size: {len(val_loader.dataset)}")
    
    # Evaluate metrics
    print("\nComputing metrics...")
    metrics = evaluate_metrics(model, val_loader, device)
    
    print("\n" + "="*60)
    print("EVALUATION METRICS")
    print("="*60)
    print(f"Total Loss:          {metrics['total_loss']:.4f}")
    print(f"Reconstruction Loss: {metrics['recon_loss']:.4f}")
    print(f"KL Divergence:       {metrics['kl_loss']:.4f}")
    print(f"Samples Evaluated:   {metrics['num_samples']}")
    print("="*60)
    
    # Save metrics to file
    metrics_file = output_path / f"{ckpt_name}_metrics.txt"
    with open(metrics_file, 'w') as f:
        f.write("VAE Evaluation Metrics\n")
        f.write("="*60 + "\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"Latent Dim: {model.latent_dim}\n")
        f.write(f"Beta: {model.beta}\n")
        if 'epoch' in checkpoint:
            f.write(f"Epoch: {checkpoint['epoch']}\n")
        f.write("="*60 + "\n")
        f.write(f"Total Loss:          {metrics['total_loss']:.4f}\n")
        f.write(f"Reconstruction Loss: {metrics['recon_loss']:.4f}\n")
        f.write(f"KL Divergence:       {metrics['kl_loss']:.4f}\n")
        f.write(f"Samples Evaluated:   {metrics['num_samples']}\n")
    
    print(f"\nMetrics saved to: {metrics_file}")
    
    # Generate reconstruction grid
    print("\nGenerating reconstruction grid...")
    recon_save_path = output_path / f"{ckpt_name}_reconstructions.png"
    recon_grid = generate_reconstruction_grid(
        model, val_loader, device, num_recon_images, str(recon_save_path)
    )
    
    # Generate samples grid
    print("Generating samples grid...")
    samples_save_path = output_path / f"{ckpt_name}_samples.png"
    samples_grid = generate_samples_grid(
        model, device, num_samples, str(samples_save_path)
    )
    
    # Visualize both grids
    print("Creating combined visualization...")
    viz_save_path = output_path / f"{ckpt_name}_visualization.png"
    visualize_grids(recon_grid, samples_grid, str(viz_save_path))
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
    print(f"Results saved to: {output_path}")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate VAE model")
    parser.add_argument(
        "checkpoint",
        type=str,
        help="Path to model checkpoint file (.pth)"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="./data",
        help="Root directory for dataset (default: ./data)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./evaluation_results",
        help="Directory to save evaluation results (default: ./evaluation_results)"
    )
    parser.add_argument(
        "--num-recon",
        type=int,
        default=16,
        help="Number of images for reconstruction grid (default: 16)"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=64,
        help="Number of samples to generate (default: 64)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for evaluation (default: 128)"
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of data loader workers (default: 0)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=['cuda', 'cpu'],
        default=None,
        help="Device to use (default: auto-detect)"
    )
    
    args = parser.parse_args()
    
    # Check if checkpoint exists
    if not Path(args.checkpoint).exists():
        print(f"Error: Checkpoint file not found: {args.checkpoint}")
        return
    
    evaluate_model(
        checkpoint_path=args.checkpoint,
        data_root=args.data_root,
        output_dir=args.output_dir,
        num_recon_images=args.num_recon,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device
    )


if __name__ == "__main__":
    main()
