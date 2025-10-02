# Simple Pix2PixHD Model using Hugging Face

A simple implementation of Pix2PixHD using pre-trained models from Hugging Face. This project leverages Stable Diffusion with ControlNet to provide high-quality image-to-image translation capabilities.

## Features

- **Text-to-Image Generation**: Generate images from text descriptions
- **Image-to-Image Translation**: Convert sketches, photos, or any input image to desired output
- **ControlNet Integration**: Use edge detection (Canny) for precise control over image generation
- **Batch Processing**: Generate multiple images at once
- **Flexible Parameters**: Customize generation with various parameters
- **Easy-to-Use API**: Simple Python interface for all operations

## Installation

1. **Clone or download this repository**
   ```bash
   git clone <your-repo-url>
   cd pix2pixhd-scratch
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**
   ```bash
   python -c "import torch; print('PyTorch version:', torch.__version__)"
   python -c "import diffusers; print('Diffusers version:', diffusers.__version__)"
   ```

## Quick Start

### Basic Usage

```python
from pix2pixhd_model import Pix2PixHDModel

# Initialize the model
model = Pix2PixHDModel()

# Generate image from text
result = model.generate_image(
    prompt="a beautiful modern house with a garden",
    num_inference_steps=20
)

# Save the result
model.save_image(result, "output/my_house.png")
```

### Image-to-Image Translation

```python
# Convert sketch to realistic image
result = model.generate_image(
    prompt="a photorealistic house with modern architecture",
    input_image="path/to/sketch.png",
    use_controlnet=True  # Uses Canny edge detection
)

model.save_image(result, "output/realistic_house.png")
```

### Command Line Usage

```bash
# Text-to-image generation
python pix2pixhd_model.py --prompt "a beautiful house with a garden"

# Image-to-image translation
python pix2pixhd_model.py --prompt "modern house" --input "sketch.png" --output "result.png"

# With custom parameters
python pix2pixhd_model.py --prompt "futuristic house" --input "input.jpg" --steps 30 --guidance 8.0
```

## Examples

Run the example script to see various use cases:

```bash
python example_usage.py
```

This will run 5 different examples:
1. **Text-to-Image**: Generate house images from text descriptions
2. **Sketch-to-House**: Convert simple sketches to realistic houses using ControlNet
3. **Direct Image Translation**: Modify existing images without ControlNet
4. **Batch Generation**: Generate multiple images at once
5. **Parameter Experiments**: Test different parameter combinations

## Model Details

### Pre-trained Models Used

- **Base Model**: `runwayml/stable-diffusion-v1-5`
- **ControlNet**: `lllyasviel/sd-controlnet-canny`

### Key Features

- **Automatic Device Detection**: Automatically uses GPU (CUDA/MPS) if available, falls back to CPU
- **Memory Optimization**: Uses efficient attention mechanisms when available
- **Flexible Input**: Accepts file paths or PIL Images
- **Multiple Generation Modes**: ControlNet, direct img2img, or text-to-image

## API Reference

### Pix2PixHDModel Class

#### Initialization
```python
model = Pix2PixHDModel(
    model_name="runwayml/stable-diffusion-v1-5",
    controlnet_name="lllyasviel/sd-controlnet-canny",
    device="auto"  # "auto", "cuda", "cpu", "mps"
)
```

#### Main Methods

##### `generate_image()`
Generate a single image with various options:

```python
result = model.generate_image(
    prompt="your prompt here",
    input_image=None,  # Optional: path or PIL Image
    negative_prompt="blurry, low quality",
    num_inference_steps=20,
    guidance_scale=7.5,
    controlnet_conditioning_scale=1.0,
    use_controlnet=True,
    strength=0.8  # For img2img only
)
```

##### `batch_generate()`
Generate multiple images in batch:

```python
results = model.batch_generate(
    prompts=["prompt 1", "prompt 2", "prompt 3"],
    input_images=[None, "image1.png", "image2.png"],  # Optional
    **kwargs  # Same as generate_image()
)
```

##### `create_canny_edge()`
Create Canny edge detection from input image:

```python
edge_image = model.create_canny_edge(input_image)
```

## Parameters Guide

### Key Parameters

- **`num_inference_steps`**: Number of denoising steps (10-50, higher = better quality but slower)
- **`guidance_scale`**: How closely to follow the prompt (5-15, higher = more prompt adherence)
- **`controlnet_conditioning_scale`**: How much to follow the control image (0.5-2.0)
- **`strength`**: How much to modify input image in img2img (0.1-1.0, higher = more modification)
- **`use_controlnet`**: Whether to use ControlNet (True) or direct img2img (False)

### Quality vs Speed Trade-offs

| Quality Level | Steps | Guidance | Time | Use Case |
|---------------|-------|----------|------|----------|
| Fast | 10-15 | 5-7 | ~10s | Quick previews |
| Balanced | 20-25 | 7-8 | ~20s | General use |
| High | 30-40 | 8-10 | ~40s | Final results |
| Ultra | 50+ | 10+ | ~60s+ | Professional work |

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   ```python
   # Use CPU instead
   model = Pix2PixHDModel(device="cpu")
   
   # Or reduce batch size and use fewer steps
   result = model.generate_image(prompt, num_inference_steps=15)
   ```

2. **Model Download Issues**
   - Ensure stable internet connection
   - Check Hugging Face Hub access
   - Try using a VPN if in restricted regions

3. **Low Quality Results**
   - Increase `num_inference_steps` (20-50)
   - Increase `guidance_scale` (8-12)
   - Improve prompt quality and specificity
   - Use negative prompts to avoid unwanted features

### Performance Tips

1. **GPU Acceleration**: Ensure CUDA is properly installed for NVIDIA GPUs
2. **Memory Management**: Use `torch.cuda.empty_cache()` if running multiple generations
3. **Batch Processing**: Use `batch_generate()` for multiple images to amortize model loading time

## File Structure

```
pix2pixhd-scratch/
├── pix2pixhd_model.py      # Main model implementation
├── example_usage.py        # Example usage scripts
├── requirements.txt        # Dependencies
├── README.md              # This file
├── input/                 # Input images
├── output/                # Generated images
├── models/                # Downloaded models (auto-created)
└── examples/              # Additional examples
```

## License

This project uses pre-trained models from Hugging Face. Please check the individual model licenses:
- [Stable Diffusion License](https://huggingface.co/runwayml/stable-diffusion-v1-5)
- [ControlNet License](https://huggingface.co/lllyasviel/sd-controlnet-canny)

## Contributing

Feel free to contribute by:
- Adding new example use cases
- Improving the model interface
- Adding support for other ControlNet types
- Optimizing performance

## Acknowledgments

- [Hugging Face](https://huggingface.co/) for providing the pre-trained models
- [NVIDIA](https://github.com/NVIDIA/pix2pixHD) for the original Pix2PixHD implementation
- [Stability AI](https://stability.ai/) for Stable Diffusion
- [ControlNet](https://github.com/lllyasviel/ControlNet) for the control mechanisms

## Support

If you encounter any issues:
1. Check the troubleshooting section above
2. Verify your dependencies are correctly installed
3. Check that you have sufficient GPU/CPU resources
4. Try with simpler prompts and default parameters first
