"""
Complete Pix2PixHD Implementation
Combines modern Stable Diffusion approach with classic Pix2Pix for maps.
This is the streamlined, all-in-one version.
"""

import torch
import numpy as np
from PIL import Image
import cv2
import os
import argparse
from typing import Optional, Union, List

# Core imports
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from diffusers import StableDiffusionImg2ImgPipeline
import matplotlib.pyplot as plt

# Optional imports for classic Pix2Pix
try:
    from transformers import Pix2PixForConditionalGeneration
    from torchvision import transforms
    from torchvision.utils import save_image
    HUGGAN_AVAILABLE = True
except ImportError:
    HUGGAN_AVAILABLE = False
    print("Note: Classic Pix2Pix not available. Map conversion features disabled.")

# Import our custom GAN implementation
try:
    from pix2pixhd_gan import Pix2PixHDGAN, train_pix2pixhd_gan, Pix2PixDataset
    GAN_AVAILABLE = True
except ImportError:
    GAN_AVAILABLE = False
    print("Note: Custom GAN implementation not available.")


class Pix2PixHDComplete:
    """
    Complete Pix2PixHD implementation with both modern and classic approaches.
    
    Features:
    - Style transfer & enhancement (Stable Diffusion + ControlNet)
    - Satellite to street map conversion (Classic Pix2Pix)
    - Text-to-image generation
    - Unified interface for all capabilities
    """
    
    def __init__(self, 
                 model_name: str = "runwayml/stable-diffusion-v1-5",
                 controlnet_name: str = "lllyasviel/sd-controlnet-canny",
                 device: str = "auto",
                 use_gan: bool = False,
                 gan_model_path: Optional[str] = None):
        """
        Initialize the complete Pix2PixHD model.
        
        Args:
            model_name: Hugging Face model name for the base diffusion model
            controlnet_name: Hugging Face model name for ControlNet
            device: Device to run the model on ('auto', 'cuda', 'cpu')
            use_gan: Whether to use custom GAN architecture instead of diffusion models
            gan_model_path: Path to trained GAN model (required if use_gan=True)
        """
        self.device = self._get_device(device)
        self.model_name = model_name
        self.controlnet_name = controlnet_name
        self.use_gan = use_gan
        self.gan_model_path = gan_model_path
        
        print(f"Loading Pix2PixHD Complete on {self.device}...")
        
        if use_gan:
            # Load custom GAN architecture
            self._load_gan_model()
        else:
            # Load modern diffusion models
            self._load_diffusion_models()
            
            # Load classic Pix2Pix model (if available)
            if HUGGAN_AVAILABLE:
                self._load_classic_pix2pix()
            else:
                self.maps_generator = None
            
        print("✓ Pix2PixHD Complete loaded successfully!")
    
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
    
    def _load_diffusion_models(self):
        """Load the modern Stable Diffusion models."""
        try:
            # Load ControlNet
            self.controlnet = ControlNetModel.from_pretrained(
                self.controlnet_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
            # Load the main pipeline with ControlNet
            self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
                self.model_name,
                controlnet=self.controlnet,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                safety_checker=None,
                requires_safety_checker=False
            )
            
            # Also load img2img pipeline for direct image translation
            self.img2img_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                safety_checker=None,
                requires_safety_checker=False
            )
            
            self.pipe.to(self.device)
            self.img2img_pipe.to(self.device)
            
            # Enable memory efficient attention if available
            if hasattr(self.pipe, 'enable_xformers_memory_efficient_attention'):
                try:
                    self.pipe.enable_xformers_memory_efficient_attention()
                    self.img2img_pipe.enable_xformers_memory_efficient_attention()
                except:
                    pass
            
            print("✓ Modern diffusion models loaded")
            
        except Exception as e:
            print(f"Error loading diffusion models: {e}")
            raise
    
    def _load_classic_pix2pix(self):
        """Load the classic Pix2Pix model for maps."""
        try:
            self.maps_generator = Pix2PixForConditionalGeneration.from_pretrained("timbrooks/instruct-pix2pix")
            self.maps_generator.to(self.device)
            self.maps_generator.eval()
            
            # Define transforms for classic Pix2Pix
            self.classic_transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            
            self.classic_inverse_transform = transforms.Compose([
                transforms.Normalize(mean=[-1, -1, -1], std=[2, 2, 2]),
                transforms.ToPILImage()
            ])
            
            print("✓ Classic Pix2Pix model loaded")
            
        except Exception as e:
            print(f"Warning: Could not load classic Pix2Pix: {e}")
            self.maps_generator = None
    
    def _load_gan_model(self):
        """Load the custom GAN model."""
        try:
            if not GAN_AVAILABLE:
                raise ImportError("GAN implementation not available")
            
            # Initialize GAN
            self.gan_model = Pix2PixHDGAN(device=self.device)
            
            # Load trained model if path provided
            if self.gan_model_path and os.path.exists(self.gan_model_path):
                self.gan_model.load_model(self.gan_model_path)
                print("✓ Custom GAN model loaded with trained weights")
            else:
                print("✓ Custom GAN model initialized (untrained)")
                if self.gan_model_path:
                    print(f"Warning: Model path {self.gan_model_path} not found. Using untrained model.")
            
            # Set other models to None when using GAN
            self.pipe = None
            self.img2img_pipe = None
            self.controlnet = None
            self.maps_generator = None
            
        except Exception as e:
            print(f"Error loading GAN model: {e}")
            raise
    
    def preprocess_image(self, image_path: str, target_size: tuple = (512, 512)) -> Image.Image:
        """Preprocess input image for the model."""
        image = Image.open(image_path).convert("RGB")
        image = image.resize(target_size, Image.Resampling.LANCZOS)
        return image
    
    def create_canny_edge(self, image: Image.Image) -> Image.Image:
        """Create Canny edge detection from input image."""
        img_array = np.array(image)
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        edge_image = Image.fromarray(edges).convert("RGB")
        return edge_image
    
    def generate_image(self, 
                      prompt: str,
                      input_image: Optional[Union[str, Image.Image]] = None,
                      mode: str = "style",
                      negative_prompt: str = "blurry, low quality, distorted, ugly",
                      num_inference_steps: int = 20,
                      guidance_scale: float = 7.5,
                      controlnet_conditioning_scale: float = 1.0,
                      use_controlnet: bool = True,
                      strength: float = 0.8) -> Image.Image:
        """
        Generate image using the appropriate model based on mode.
        
        Args:
            prompt: Text description of desired output
            input_image: Input image path or PIL Image (optional)
            mode: Generation mode ('style', 'satellite-to-map', 'map-to-satellite')
            negative_prompt: Negative prompt to avoid unwanted features
            num_inference_steps: Number of denoising steps
            guidance_scale: How closely to follow the prompt
            controlnet_conditioning_scale: How much to follow the control image
            use_controlnet: Whether to use ControlNet or direct img2img
            strength: How much to modify the input image (0-1)
            
        Returns:
            Generated PIL Image
        """
        
        if self.use_gan:
            # Use custom GAN architecture
            return self._generate_with_gan(input_image)
        
        elif mode in ["satellite-to-map", "map-to-satellite"]:
            # Use classic Pix2Pix for map conversion
            if not HUGGAN_AVAILABLE or self.maps_generator is None:
                raise ValueError("Classic Pix2Pix model not available. Map conversion features disabled.")
            
            return self._generate_map_conversion(input_image, mode)
        
        else:
            # Use modern diffusion models for style transfer
            return self._generate_style_transfer(
                prompt, input_image, negative_prompt, num_inference_steps,
                guidance_scale, controlnet_conditioning_scale, use_controlnet, strength
            )
    
    def _generate_map_conversion(self, input_image: Union[str, Image.Image], mode: str) -> Image.Image:
        """Generate map conversion using classic Pix2Pix."""
        if isinstance(input_image, str):
            input_image = Image.open(input_image).convert("RGB")
        
        # Preprocess for classic Pix2Pix
        input_tensor = self.classic_transform(input_image).unsqueeze(0).to(self.device)
        
        # Generate using classic Pix2Pix
        with torch.no_grad():
            output_tensor = self.maps_generator(input_tensor)
        
        # Convert back to PIL Image
        output_tensor = output_tensor.squeeze(0)
        output_image = self.classic_inverse_transform(output_tensor)
        
        return output_image
    
    def _generate_with_gan(self, input_image: Union[str, Image.Image]) -> Image.Image:
        """Generate image using custom GAN architecture."""
        if input_image is None:
            raise ValueError("Input image is required for GAN generation")
        
        # Preprocess input image for GAN
        if isinstance(input_image, str):
            input_tensor = self.gan_model._preprocess_image(input_image)
        else:
            # Convert PIL image to tensor
            transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
            input_tensor = transform(input_image)
        
        # Generate with GAN
        output_tensor = self.gan_model.generate(input_tensor)
        
        # Convert back to PIL Image
        output_tensor = output_tensor * 0.5 + 0.5  # Denormalize from [-1,1] to [0,1]
        output_tensor = torch.clamp(output_tensor, 0, 1)
        
        # Convert tensor to PIL
        to_pil = transforms.ToPILImage()
        output_image = to_pil(output_tensor)
        
        return output_image
    
    def _generate_style_transfer(self, 
                               prompt: str,
                               input_image: Optional[Union[str, Image.Image]],
                               negative_prompt: str,
                               num_inference_steps: int,
                               guidance_scale: float,
                               controlnet_conditioning_scale: float,
                               use_controlnet: bool,
                               strength: float) -> Image.Image:
        """Generate style transfer using modern diffusion models."""
        
        if input_image is not None:
            if isinstance(input_image, str):
                input_image = self.preprocess_image(input_image)
            
            if use_controlnet:
                # Use ControlNet with Canny edges
                control_image = self.create_canny_edge(input_image)
                
                result = self.pipe(
                    prompt=prompt,
                    image=control_image,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    controlnet_conditioning_scale=controlnet_conditioning_scale,
                    generator=torch.Generator(device=self.device).manual_seed(42)
                ).images[0]
            else:
                # Use direct img2img
                result = self.img2img_pipe(
                    prompt=prompt,
                    image=input_image,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    strength=strength,
                    generator=torch.Generator(device=self.device).manual_seed(42)
                ).images[0]
        else:
            # Text-to-image generation
            random_image = torch.randn(1, 3, 512, 512, device=self.device)
            result = self.img2img_pipe(
                prompt=prompt,
                image=random_image,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                strength=1.0,
                generator=torch.Generator(device=self.device).manual_seed(42)
            ).images[0]
        
        return result
    
    def save_image(self, image: Image.Image, output_path: str):
        """Save generated image to file."""
        image.save(output_path)
        print(f"Image saved to: {output_path}")
    
    def display_comparison(self, 
                          original: Image.Image, 
                          generated: Image.Image, 
                          title: str = "Pix2PixHD Result"):
        """Display original and generated images side by side."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        axes[0].imshow(original)
        axes[0].set_title("Original")
        axes[0].axis('off')
        
        axes[1].imshow(generated)
        axes[1].set_title("Generated")
        axes[1].axis('off')
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()
    
    def train_gan(self, 
                  input_dir: str, 
                  target_dir: str,
                  epochs: int = 100,
                  batch_size: int = 4,
                  save_interval: int = 10,
                  model_save_path: str = "pix2pixhd_gan_model.pth"):
        """
        Train the GAN model with paired input/target images.
        
        Args:
            input_dir: Directory containing input images
            target_dir: Directory containing target images
            epochs: Number of training epochs
            batch_size: Batch size for training
            save_interval: Save model every N epochs
            model_save_path: Path to save trained model
        """
        if not self.use_gan:
            raise ValueError("GAN training is only available when use_gan=True")
        
        if not GAN_AVAILABLE:
            raise ImportError("GAN implementation not available")
        
        # Train the GAN
        trained_gan = train_pix2pixhd_gan(
            input_dir=input_dir,
            target_dir=target_dir,
            epochs=epochs,
            batch_size=batch_size,
            save_interval=save_interval,
            model_save_path=model_save_path
        )
        
        # Update our GAN model
        self.gan_model = trained_gan
        self.gan_model_path = model_save_path
        
        print("✓ GAN training completed!")
        return trained_gan


def main():
    """Example usage of the complete Pix2PixHD model."""
    parser = argparse.ArgumentParser(description="Complete Pix2PixHD - All models in one")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt for generation")
    parser.add_argument("--input", type=str, help="Path to input image")
    parser.add_argument("--output", type=str, default="output/generated_image.png", help="Output image path")
    parser.add_argument("--mode", type=str, choices=["style", "satellite-to-map", "map-to-satellite"], 
                       default="style", help="Generation mode")
    parser.add_argument("--no-controlnet", action="store_true", help="Use direct img2img instead of ControlNet")
    parser.add_argument("--steps", type=int, default=20, help="Number of inference steps")
    parser.add_argument("--guidance", type=float, default=7.5, help="Guidance scale")
    parser.add_argument("--use-gan", action="store_true", help="Use custom GAN architecture instead of diffusion models")
    parser.add_argument("--gan-model", type=str, help="Path to trained GAN model (required if --use-gan)")
    parser.add_argument("--train-gan", action="store_true", help="Train GAN model instead of generating")
    parser.add_argument("--input-dir", type=str, help="Input directory for GAN training")
    parser.add_argument("--target-dir", type=str, help="Target directory for GAN training")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    
    args = parser.parse_args()
    
    # Handle GAN training mode
    if args.train_gan:
        if not args.input_dir or not args.target_dir:
            print("Error: --input-dir and --target-dir are required for GAN training")
            return
        
        # Initialize model with GAN
        model = Pix2PixHDComplete(use_gan=True)
        
        # Train GAN
        model.train_gan(
            input_dir=args.input_dir,
            target_dir=args.target_dir,
            epochs=args.epochs
        )
        return
    
    # Initialize model
    model = Pix2PixHDComplete(
        use_gan=args.use_gan,
        gan_model_path=args.gan_model
    )
    
    # Validate GAN mode requirements
    if args.use_gan and not args.input:
        print("Error: Input image is required when using GAN mode")
        return
    
    # Generate image
    input_image = None
    if args.input:
        input_image = args.input
    
    if args.use_gan:
        # GAN generation (no prompt needed)
        result = model.generate_image(
            prompt="",  # Not used in GAN mode
            input_image=input_image,
            mode=args.mode
        )
    else:
        # Diffusion model generation
        result = model.generate_image(
            prompt=args.prompt,
            input_image=input_image,
            mode=args.mode,
            use_controlnet=not args.no_controlnet,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance
        )
    
    # Save result
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    model.save_image(result, args.output)
    
    # Display comparison if input image provided
    if args.input and (args.mode == "style" or args.use_gan):
        original = model.preprocess_image(args.input)
        model.display_comparison(original, result)


if __name__ == "__main__":
    main()
