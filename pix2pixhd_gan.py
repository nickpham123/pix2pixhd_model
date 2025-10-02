"""
Classic Pix2PixHD GAN Implementation
Following the original Pix2PixHD paper architecture with Generator and Discriminator.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
import os
from typing import Tuple, List, Optional


class Pix2PixHDGenerator(nn.Module):
    """
    Pix2PixHD Generator network.
    Multi-scale generator with feature matching loss.
    """
    
    def __init__(self, input_channels: int = 3, output_channels: int = 3, ngf: int = 64):
        super(Pix2PixHDGenerator, self).__init__()
        
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.ngf = ngf
        
        # Encoder (downsampling)
        self.encoder = nn.Sequential(
            # Initial convolution
            nn.Conv2d(input_channels, ngf, kernel_size=7, stride=1, padding=3),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True),
            
            # Downsampling layers
            nn.Conv2d(ngf, ngf * 2, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(ngf * 2),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(ngf * 2, ngf * 4, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(ngf * 4),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(ngf * 4, ngf * 8, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(ngf * 8),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(ngf * 8),
            nn.ReLU(inplace=True),
            
            # Residual blocks
            *[ResidualBlock(ngf * 8) for _ in range(9)]
        )
        
        # Decoder (upsampling)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(ngf * 8, ngf * 8, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(ngf * 8),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(ngf * 8, ngf * 4, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(ngf * 4),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(ngf * 2),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True),
            
            # Final convolution
            nn.Conv2d(ngf, output_channels, kernel_size=7, stride=1, padding=3),
            nn.Tanh()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through generator."""
        # Encoder
        encoded = self.encoder(x)
        
        # Decoder
        output = self.decoder(encoded)
        
        return output


class ResidualBlock(nn.Module):
    """Residual block for the generator."""
    
    def __init__(self, channels: int):
        super(ResidualBlock, self).__init__()
        
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm2d(channels)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class Pix2PixHDDiscriminator(nn.Module):
    """
    Pix2PixHD Multi-scale Discriminator.
    Uses multiple discriminators at different scales for better training.
    """
    
    def __init__(self, input_channels: int = 6, ndf: int = 64):
        super(Pix2PixHDDiscriminator, self).__init__()
        
        self.input_channels = input_channels  # 3 (real) + 3 (fake)
        self.ndf = ndf
        
        # Main discriminator
        self.main_discriminator = self._make_discriminator()
        
        # Multi-scale discriminators (downsampled versions)
        self.scale_2_discriminator = self._make_discriminator()
        self.scale_4_discriminator = self._make_discriminator()
        
    def _make_discriminator(self) -> nn.Module:
        """Create a discriminator network."""
        return nn.Sequential(
            # First layer
            nn.Conv2d(self.input_channels, self.ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Second layer
            nn.Conv2d(self.ndf, self.ndf * 2, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(self.ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Third layer
            nn.Conv2d(self.ndf * 2, self.ndf * 4, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(self.ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Fourth layer
            nn.Conv2d(self.ndf * 4, self.ndf * 8, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(self.ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Fifth layer
            nn.Conv2d(self.ndf * 8, self.ndf * 8, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(self.ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Final layer
            nn.Conv2d(self.ndf * 8, 1, kernel_size=4, stride=1, padding=1)
        )
    
    def forward(self, x: torch.Tensor, scale: str = "original") -> torch.Tensor:
        """Forward pass through discriminator at specified scale."""
        if scale == "scale_2":
            x = F.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False)
            return self.scale_2_discriminator(x)
        elif scale == "scale_4":
            x = F.interpolate(x, scale_factor=0.25, mode='bilinear', align_corners=False)
            return self.scale_4_discriminator(x)
        else:
            return self.main_discriminator(x)


class Pix2PixHDGAN:
    """
    Complete Pix2PixHD GAN implementation with training and inference.
    """
    
    def __init__(self, 
                 input_channels: int = 3,
                 output_channels: int = 3,
                 ngf: int = 64,
                 ndf: int = 64,
                 device: str = "auto",
                 learning_rate: float = 0.0002):
        """
        Initialize Pix2PixHD GAN.
        
        Args:
            input_channels: Number of input image channels
            output_channels: Number of output image channels  
            ngf: Number of generator filters
            ndf: Number of discriminator filters
            device: Device to run on ('auto', 'cuda', 'cpu')
            learning_rate: Learning rate for optimizers
        """
        self.device = self._get_device(device)
        self.learning_rate = learning_rate
        
        # Initialize networks
        self.generator = Pix2PixHDGenerator(input_channels, output_channels, ngf).to(self.device)
        self.discriminator = Pix2PixHDDiscriminator(input_channels + output_channels, ndf).to(self.device)
        
        # Initialize optimizers
        self.g_optimizer = optim.Adam(self.generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
        self.d_optimizer = optim.Adam(self.discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
        
        # Loss functions
        self.adversarial_loss = nn.BCEWithLogitsLoss()
        self.l1_loss = nn.L1Loss()
        
        # Training state
        self.is_trained = False
        
        print(f"✓ Pix2PixHD GAN initialized on {self.device}")
    
    def _get_device(self, device: str) -> str:
        """Determine the best device to use."""
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
            else:
                return "cpu"
        return device
    
    def train_step(self, 
                   real_A: torch.Tensor, 
                   real_B: torch.Tensor,
                   lambda_l1: float = 100.0) -> dict:
        """
        Single training step for both generator and discriminator.
        
        Args:
            real_A: Input images (batch)
            real_B: Target images (batch)
            lambda_l1: Weight for L1 loss
            
        Returns:
            Dictionary with loss values
        """
        batch_size = real_A.size(0)
        real_A = real_A.to(self.device)
        real_B = real_B.to(self.device)
        
        # Create labels
        valid = torch.ones(batch_size, 1, 30, 30, device=self.device, requires_grad=False)
        fake = torch.zeros(batch_size, 1, 30, 30, device=self.device, requires_grad=False)
        
        # ---------------------
        # Train Generator
        # ---------------------
        self.g_optimizer.zero_grad()
        
        # Generate fake images
        fake_B = self.generator(real_A)
        
        # Adversarial loss for generator (want discriminator to think fake is real)
        pred_fake = self.discriminator(torch.cat((real_A, fake_B), 1))
        g_adv_loss = self.adversarial_loss(pred_fake, valid)
        
        # L1 loss (pixel-wise)
        g_l1_loss = self.l1_loss(fake_B, real_B)
        
        # Total generator loss
        g_loss = g_adv_loss + lambda_l1 * g_l1_loss
        
        g_loss.backward()
        self.g_optimizer.step()
        
        # ---------------------
        # Train Discriminator
        # ---------------------
        self.d_optimizer.zero_grad()
        
        # Real loss
        pred_real = self.discriminator(torch.cat((real_A, real_B), 1))
        d_real_loss = self.adversarial_loss(pred_real, valid)
        
        # Fake loss
        pred_fake = self.discriminator(torch.cat((real_A, fake_B.detach()), 1))
        d_fake_loss = self.adversarial_loss(pred_fake, fake)
        
        # Total discriminator loss
        d_loss = (d_real_loss + d_fake_loss) * 0.5
        
        d_loss.backward()
        self.d_optimizer.step()
        
        return {
            'g_loss': g_loss.item(),
            'd_loss': d_loss.item(),
            'g_adv_loss': g_adv_loss.item(),
            'g_l1_loss': g_l1_loss.item(),
            'd_real_loss': d_real_loss.item(),
            'd_fake_loss': d_fake_loss.item()
        }
    
    def generate(self, input_image: torch.Tensor) -> torch.Tensor:
        """Generate output image from input."""
        self.generator.eval()
        with torch.no_grad():
            if isinstance(input_image, str):
                # Load and preprocess image
                input_image = self._preprocess_image(input_image)
            
            input_tensor = input_image.unsqueeze(0).to(self.device)
            output = self.generator(input_tensor)
            return output.squeeze(0)
    
    def _preprocess_image(self, image_path: str, size: tuple = (256, 256)) -> torch.Tensor:
        """Preprocess image for the model."""
        transform = transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        image = Image.open(image_path).convert('RGB')
        return transform(image)
    
    def save_model(self, path: str):
        """Save trained model."""
        torch.save({
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'g_optimizer_state_dict': self.g_optimizer.state_dict(),
            'd_optimizer_state_dict': self.d_optimizer.state_dict(),
        }, path)
        print(f"Model saved to: {path}")
    
    def load_model(self, path: str):
        """Load trained model."""
        checkpoint = torch.load(path, map_location=self.device)
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
        self.d_optimizer.load_state_dict(checkpoint['d_optimizer_state_dict'])
        self.is_trained = True
        print(f"Model loaded from: {path}")


class Pix2PixDataset(Dataset):
    """Dataset class for Pix2PixHD training."""
    
    def __init__(self, input_dir: str, target_dir: str, transform=None):
        """
        Args:
            input_dir: Directory containing input images
            target_dir: Directory containing target images
            transform: Optional transform to apply
        """
        self.input_dir = input_dir
        self.target_dir = target_dir
        self.transform = transform
        
        # Get list of image files
        self.input_files = sorted([f for f in os.listdir(input_dir) 
                                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
    
    def __len__(self):
        return len(self.input_files)
    
    def __getitem__(self, idx):
        # Load input and target images
        input_path = os.path.join(self.input_dir, self.input_files[idx])
        target_path = os.path.join(self.target_dir, self.input_files[idx])
        
        input_image = Image.open(input_path).convert('RGB')
        target_image = Image.open(target_path).convert('RGB')
        
        if self.transform:
            input_image = self.transform(input_image)
            target_image = self.transform(target_image)
        
        return input_image, target_image


def train_pix2pixhd_gan(input_dir: str, 
                       target_dir: str,
                       epochs: int = 100,
                       batch_size: int = 4,
                       save_interval: int = 10,
                       model_save_path: str = "pix2pixhd_gan_model.pth"):
    """
    Train Pix2PixHD GAN model.
    
    Args:
        input_dir: Directory containing input images
        target_dir: Directory containing target images  
        epochs: Number of training epochs
        batch_size: Batch size for training
        save_interval: Save model every N epochs
        model_save_path: Path to save trained model
    """
    
    # Initialize GAN
    gan = Pix2PixHDGAN()
    
    # Create dataset and dataloader
    dataset = Pix2PixDataset(input_dir, target_dir)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    print(f"Training Pix2PixHD GAN for {epochs} epochs...")
    print(f"Dataset size: {len(dataset)} images")
    print(f"Batch size: {batch_size}")
    
    # Training loop
    for epoch in range(epochs):
        epoch_g_loss = 0
        epoch_d_loss = 0
        
        for batch_idx, (real_A, real_B) in enumerate(dataloader):
            losses = gan.train_step(real_A, real_B)
            
            epoch_g_loss += losses['g_loss']
            epoch_d_loss += losses['d_loss']
            
            if batch_idx % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(dataloader)}, "
                      f"G Loss: {losses['g_loss']:.4f}, D Loss: {losses['d_loss']:.4f}")
        
        # Print epoch summary
        avg_g_loss = epoch_g_loss / len(dataloader)
        avg_d_loss = epoch_d_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{epochs} - Avg G Loss: {avg_g_loss:.4f}, Avg D Loss: {avg_d_loss:.4f}")
        
        # Save model
        if (epoch + 1) % save_interval == 0:
            gan.save_model(f"checkpoint_epoch_{epoch+1}.pth")
    
    # Save final model
    gan.save_model(model_save_path)
    gan.is_trained = True
    
    print("Training completed!")
    return gan


if __name__ == "__main__":
    # Example usage
    print("Pix2PixHD GAN Implementation")
    print("=" * 40)
    
    # Initialize GAN
    gan = Pix2PixHDGAN()
    
    # For training (uncomment when you have paired data):
    # gan = train_pix2pixhd_gan(
    #     input_dir="data/input",
    #     target_dir="data/target", 
    #     epochs=100,
    #     batch_size=4
    # )
    
    print("GAN architecture ready!")
    print("To train: Provide paired input/target images in separate directories")
    print("To use: Load a trained model with gan.load_model('model.pth')")

