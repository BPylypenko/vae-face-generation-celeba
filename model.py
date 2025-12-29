import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()

        self.conv = nn.Sequential(
            # 64×64 → 32×32
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.ReLU(),

            # 32×32 → 16×16
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),

            # 16×16 → 8×8
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(),

            # 8×8 → 4×4
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.ReLU(),
        )

        self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent_dim)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar



class Decoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()

        self.fc = nn.Linear(latent_dim, 256 * 4 * 4)

        self.deconv = nn.Sequential(
            # 4×4 → 8×8
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.ReLU(),

            # 8×8 → 16×16
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),

            # 16×16 → 32×32
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),

            # 32×32 → 64×64
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
            nn.Tanh()   # output in [-1, 1]
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(x.size(0), 256, 4, 4)
        x = self.deconv(x)
        return x


def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


class ConvVAE(nn.Module):
    def __init__(self, latent_dim=128, beta=1):
        super().__init__()
        self.latent_dim = latent_dim
        self.beta = beta
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        # logvar = torch.clamp(logvar, min=-10, max=10)
        z = reparameterize(mu, logvar)
        x_hat = self.decoder(z)
        return x_hat, mu, logvar


    def elbo_loss_function(self, x_hat, x, mu, logvar, kl_weight=1.0):
        # Reconstruction loss
        recon_loss = F.mse_loss(x_hat, x, reduction='sum')
        
        # KL divergence
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        # Total loss with β and KL weight
        loss = recon_loss + self.beta * kl_weight * kl_loss
        return loss, recon_loss, kl_loss
    