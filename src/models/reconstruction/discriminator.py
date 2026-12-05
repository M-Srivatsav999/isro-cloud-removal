"""
PatchGAN discriminator and Least-Squares GAN (LSGAN) adversarial loss
for photorealistic texture synthesis inside reconstructed cloud regions.

Conditioned on (image, cloud_mask) so the discriminator explicitly evaluates
whether reconstructed cloudy patches blend seamlessly with surrounding terrain.
"""

import torch
import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    """
    70x70-style Markovian PatchGAN discriminator conditioned on cloud mask.
    Input : concat([image (3ch), mask (1ch)]) -> (B, 4, H, W)
    Output: patch realism logits (B, 1, H', W')
    """

    def __init__(self, in_channels: int = 4, base_features: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, base_features, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_features, base_features * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_features * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_features * 2, base_features * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_features * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_features * 4, base_features * 8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_features * 8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_features * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([image, mask], dim=1))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LSGANLoss(nn.Module):
    """
    Least-Squares GAN loss (more stable than vanilla BCE GAN for image-to-image translation).
    """

    def __init__(self, real_label: float = 1.0, fake_label: float = 0.0):
        super().__init__()
        self.real_label = real_label
        self.fake_label = fake_label
        self.mse = nn.MSELoss()

    def generator_loss(self, disc_fake_logits: torch.Tensor) -> torch.Tensor:
        target = torch.full_like(disc_fake_logits, self.real_label)
        return self.mse(disc_fake_logits.float(), target.float())

    def discriminator_loss(
        self,
        disc_real_logits: torch.Tensor,
        disc_fake_logits: torch.Tensor
    ) -> torch.Tensor:
        real_target = torch.full_like(disc_real_logits, self.real_label)
        fake_target = torch.full_like(disc_fake_logits, self.fake_label)
        loss_real = self.mse(disc_real_logits.float(), real_target.float())
        loss_fake = self.mse(disc_fake_logits.float(), fake_target.float())
        return 0.5 * (loss_real + loss_fake)
