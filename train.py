import yaml
from pathlib import Path
from tqdm.auto import trange, tqdm
from types import SimpleNamespace
from typing import Literal, Callable, Optional, Tuple, Dict, List

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from utils import (
    merge_configs, 
    dict_to_namespace, 
    seed_worker, 
    set_seed, 
    get_celeba_transforms,
    get_celeba_loader,
    plot_vae_training_curves
)
from model import ConvVAE


DEFAULT_CONFIG = {
    "experiment": {"seed": 42},
    "data": {
        "batch_size": 128,
        "num_workers": 0,
        "root": "./data"
    },
    "training": {"epochs": 50},
    "model": {"latent_dim": 128, "beta": 1},
    "logging": {"output_dir": None}
}


def load_config(config_path: str = "config.yaml") -> SimpleNamespace:
    """
    Loads and merges configuration from YAML file with defaults.
    
    Args:
        config_path (str): Path to the YAML configuration file.
    
    Returns:
        SimpleNamespace: Merged configuration object.
    """
    with open(config_path, "r") as f:
        user_config = yaml.safe_load(f)
    
    merged_config = merge_configs(DEFAULT_CONFIG, user_config or {})
    return dict_to_namespace(merged_config)


def setup_experiment(config_path: str = "config.yaml") -> Tuple[SimpleNamespace, torch.device]:
    """
    Initialize experiment configuration and hardware setup.
    
    Args:
        config_path (str): Path to configuration file.
    
    Returns:
        Tuple[SimpleNamespace, torch.device]: Configuration object and device.
    """
    config = load_config(config_path)
    
    # Set random seed for reproducibility
    seed = config.experiment.seed
    set_seed(seed)
    
    # Determine device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    return config, device


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int
) -> Tuple[float, float, float]:
    """
    Train the model for one epoch.
    
    Args:
        model (nn.Module): The VAE model.
        train_loader (DataLoader): Training data loader.
        optimizer (torch.optim.Optimizer): Optimizer.
        device (torch.device): Device to train on.
        epoch (int): Current epoch number.
    
    Returns:
        Tuple[float, float, float]: Average total loss, reconstruction loss, KL loss.
    """
    model.train()
    train_total_loss = 0.0
    train_recon_loss = 0.0
    train_kl_loss = 0.0

    train_pbar = tqdm(
        train_loader,
        desc=f"Epoch {epoch} [Train]",
        leave=False
    )

    for x, _ in train_pbar:
        x = x.to(device)
        
        # Forward pass
        x_hat, mu, logvar = model(x)
        loss, recon_loss, kl_loss = model.elbo_loss_function(x_hat, x, mu, logvar)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Accumulate metrics
        train_total_loss += loss.item()
        train_recon_loss += recon_loss.item()
        train_kl_loss += kl_loss.item()

        # Show current batch losses
        train_pbar.set_postfix({
            "loss": f"{loss.item():.2f}",
            "recon": f"{recon_loss.item():.2f}",
            "kl": f"{kl_loss.item():.2f}"
        })

    # Compute average per image
    num_samples = len(train_loader.dataset)
    train_total_loss /= num_samples
    train_recon_loss /= num_samples
    train_kl_loss /= num_samples

    return train_total_loss, train_recon_loss, train_kl_loss


def validate_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device
) -> Tuple[float, float, float]:
    """
    Validate the model for one epoch.
    
    Args:
        model (nn.Module): The VAE model.
        val_loader (DataLoader): Validation data loader.
        device (torch.device): Device to validate on.
    
    Returns:
        Tuple[float, float, float]: Average total loss, reconstruction loss, KL loss.
    """
    model.eval()
    val_total_loss = 0.0
    val_recon_loss = 0.0
    val_kl_loss = 0.0

    with torch.no_grad():
        for x, _ in val_loader:
            x = x.to(device)
            
            x_hat, mu, logvar = model(x)
            loss, recon_loss, kl_loss = model.elbo_loss_function(x_hat, x, mu, logvar)

            val_total_loss += loss.item()
            val_recon_loss += recon_loss.item()
            val_kl_loss += kl_loss.item()

    # Average per image
    num_samples = len(val_loader.dataset)
    val_total_loss /= num_samples
    val_recon_loss /= num_samples
    val_kl_loss /= num_samples

    return val_total_loss, val_recon_loss, val_kl_loss


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_metrics: Tuple[float, float, float],
    val_metrics: Tuple[float, float, float],
    save_dir: str
) -> None:
    """
    Save model checkpoint with metrics in filename.
    
    Args:
        model (nn.Module): The model to save.
        optimizer (torch.optim.Optimizer): The optimizer to save.
        epoch (int): Current epoch number.
        train_metrics (Tuple[float, float, float]): Train total, recon, KL losses.
        val_metrics (Tuple[float, float, float]): Val total, recon, KL losses.
        save_dir (str): Directory to save checkpoint.
    """
    train_total, train_recon, train_kl = train_metrics
    val_total, val_recon, val_kl = val_metrics
    
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "beta": model.beta,
        "train_metrics": {
            "total_loss": train_total,
            "recon_loss": train_recon,
            "kl_loss": train_kl
        },
        "val_metrics": {
            "total_loss": val_total,
            "recon_loss": val_recon,
            "kl_loss": val_kl
        }
    }
    
    filename = (
        f"vae_epoch_{epoch}_"
        f"train-{train_total:.2f}-{train_recon:.2f}-{train_kl:.2f}_"
        f"val-{val_total:.2f}-{val_recon:.2f}-{val_kl:.2f}.pth"
    )
    
    save_path = Path(save_dir) / filename
    torch.save(checkpoint, save_path)
    print(f"Checkpoint saved: {filename}")


def train_vae(
    config: SimpleNamespace,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device
) -> Dict[str, List[float]]:
    """
    Main training loop for VAE.
    
    Args:
        config (SimpleNamespace): Configuration object.
        model (nn.Module): The VAE model.
        train_loader (DataLoader): Training data loader.
        val_loader (DataLoader): Validation data loader.
        device (torch.device): Device to train on.
    
    Returns:
        Dict[str, List[float]]: Training history with all metrics.
    """
    # Extract training parameters
    num_epochs = config.training.epochs
    latent_dim = config.model.latent_dim
    beta = config.model.beta
    output_dir = config.logging.output_dir or f"models/vae_mse_B{beta}_DIM{latent_dim}"
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Initialize optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Initialize metric lists
    train_total_losses, train_recon_losses, train_kl_losses = [], [], []
    val_total_losses, val_recon_losses, val_kl_losses = [], [], []
    
    # Training loop
    for epoch in trange(1, num_epochs + 1, desc="Epochs", leave=False):
        # Train
        train_total, train_recon, train_kl = train_epoch(
            model, train_loader, optimizer, device, epoch
        )
        
        # Validate
        val_total, val_recon, val_kl = validate_epoch(
            model, val_loader, device
        )
        
        # Store metrics
        train_total_losses.append(train_total)
        train_recon_losses.append(train_recon)
        train_kl_losses.append(train_kl)
        
        val_total_losses.append(val_total)
        val_recon_losses.append(val_recon)
        val_kl_losses.append(val_kl)
        
        # Logging
        print(
            f"Epoch [{epoch}/{num_epochs}] | "
            f"Train Loss: {train_total:.4f} "
            f"(Recon {train_recon:.4f}, KL {train_kl:.4f}) | "
            f"Val Loss: {val_total:.4f} "
            f"(Recon {val_recon:.4f}, KL {val_kl:.4f})"
        )
        
        # Save checkpoint
        save_checkpoint(
            model, optimizer, epoch,
            (train_total, train_recon, train_kl),
            (val_total, val_recon, val_kl),
            output_dir
        )
    
    # Return training history
    return {
        "train_total": train_total_losses,
        "val_total": val_total_losses,
        "train_recon": train_recon_losses,
        "val_recon": val_recon_losses,
        "train_kl": train_kl_losses,
        "val_kl": val_kl_losses
    }


def main():
    """Main execution function."""
    # 1. Initialize config and hardware
    config, device = setup_experiment("config.yaml")
    
    # 2. Get Data Loaders
    train_transform = get_celeba_transforms(img_size=64, is_train=True)
    val_transform = get_celeba_transforms(img_size=64, is_train=False)
    
    train_loader = get_celeba_loader(config, "train", train_transform, seed_worker)
    val_loader = get_celeba_loader(config, "valid", val_transform, seed_worker)
    
    # 3. Initialize model
    latent_dim = config.model.latent_dim
    beta = config.model.beta
    model = ConvVAE(latent_dim=latent_dim, beta=beta).to(device)
    
    print(f"Model initialized: latent_dim={latent_dim}, beta={beta}")
    
    # 4. Train the model
    history = train_vae(config, model, train_loader, val_loader, device)
    
    # 5. Plot training curves
    configs = {
        "batch_size": config.data.batch_size,
        "epochs": config.training.epochs,
        "latent_dims": latent_dim,
        "beta": beta
    }
    
    plot_vae_training_curves(history=history, configs=configs)
    
    print("Training completed successfully!")


if __name__ == "__main__":
    main()