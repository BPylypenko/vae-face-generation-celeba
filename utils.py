import torch, random, numpy as np
import matplotlib.pyplot as plt
from types import SimpleNamespace
from typing import Literal, Callable, Optional
from torchvision import transforms, datasets
from torch.utils.data import DataLoader


def merge_configs(default: dict, user: dict) -> dict:
    """Recursively merges user config into default config."""
    for k, v in user.items():
        if isinstance(v, dict) and k in default:
            merge_configs(default[k], v)
        else:
            default[k] = v
    return default

def dict_to_namespace(d: dict) -> SimpleNamespace:
    """Recursively converts a dict to a SimpleNamespace."""
    return SimpleNamespace(**{
        k: dict_to_namespace(v) if isinstance(v, dict) else v
        for k, v in d.items()
    })


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # torch.cuda.manual_seed(seed)
    # torch.cuda.manual_seed_all(seed)

    # Ensure deterministic behavior
    # torch.use_deterministic_algorithms(True)
    # torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_celeba_transforms(
    img_size: int = 64, 
    is_train: bool = False
) -> transforms.Compose:
    """
    Creates a transformation pipeline for the CelebA dataset.

    Args:
        img_size (int): The target height and width for resizing. Defaults to 64.
        is_train (bool): If True, adds data augmentation (RandomHorizontalFlip). 
            Defaults to False.

    Returns:
        transforms.Compose: A composed PyTorch transform object.
    """
    transform_list = [
        transforms.CenterCrop(178),
        transforms.Resize(img_size),
    ]
    
    if is_train:
        transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
    
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    return transforms.Compose(transform_list)


def get_celeba_loader(
    config: SimpleNamespace,
    split: Literal["train", "valid", "test"],
    transform: transforms.Compose,
    seed_worker_fn: Optional[Callable] = None
) -> DataLoader:
    """
    Initializes a CelebA dataset and wraps it in a DataLoader.

    Args:
        config (SimpleNamespace): Configuration object with experiment, data attributes.
        split (Literal["train", "valid", "test"]): The dataset split to load.
        transform (transforms.Compose): The transformation pipeline to apply.
        seed_worker_fn (Callable, optional): Function used to seed workers 
            for reproducibility. Defaults to None.

    Returns:
        DataLoader: A PyTorch DataLoader instance configured for the specified split.
    """
    # Extract config values with safe fallbacks
    seed = getattr(config.experiment, 'seed', 42)
    batch_size = getattr(config.data, 'batch_size', 128)
    num_workers = getattr(config.data, 'num_workers', 0)
    data_root = getattr(config.data, 'root', './data')
    
    # Ensure reproducibility within the DataLoader
    generator = torch.Generator()
    generator.manual_seed(seed)

    dataset = datasets.CelebA(
        root=data_root,
        split=split,
        download=True,
        transform=transform
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker_fn,
        generator=generator,
    )


def plot_vae_training_curves(history, configs, save_path=None):
    """
    Plots Total Loss, Reconstruction Loss, and KL Divergence for VAE training.
    
    Args:
        history (dict): Dictionary containing lists for 'train_total', 'val_total', 
                        'train_recon', 'val_recon', 'train_kl', and 'val_kl'.
        configs (dict): Dictionary with keys 'batch_size', 'epochs', 'latent_dims', and 'beta'.
        save_path (str, optional): Custom path to save the figure. If None, generates 
                                   a filename based on configs.
    """
    
    # Extract config values for readability
    bs = configs.get('batch_size')
    ep = configs.get('epochs')
    ld = configs.get('latent_dims')
    beta = configs.get('beta')

    plt.figure(figsize=(16, 5))
    plt.suptitle(
        f"Basic Arch, BATCH_SIZE={bs}, NUM_EPOCHS={ep}, LATENT_DIMS={ld}, BETA={beta}",
        fontsize=14
    )

    # Define subplots configuration: (subplot_index, title, train_key, val_key, label_suffix)
    plots = [
        (1, "Total Loss", "train_total", "val_total", "Total"),
        (2, "Reconstruction Loss", "train_recon", "val_recon", "Recon"),
        (3, "KL Divergence", "train_kl", "val_kl", "KL")
    ]

    for idx, title, t_key, v_key, suffix in plots:
        plt.subplot(1, 3, idx)
        plt.plot(history[t_key], label=f'Train {suffix}')
        plt.plot(history[v_key], label=f'Val {suffix}')
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()

    # Handle Saving
    if save_path is None:
        save_path = f"vae_train_curves_BS{bs}_EP{ep}_LD{ld}_B{beta}.png"
    
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()