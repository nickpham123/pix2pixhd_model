# Output Directory

This directory stores generated images and results from the Pix2PixHD model.

## Purpose
- **Generated Images**: All outputs from the model
- **Comparison Images**: Side-by-side comparisons
- **Batch Results**: Results from batch processing
- **Experiment Results**: Outputs from parameter experiments

## Auto-Generated Content
When you run examples or generate images, they will be saved here:
```
output/
├── generated_image.png           # Single image generation
├── text_to_image_example.png     # From example_usage.py
├── sketch_to_house_controlnet.png
├── direct_img2img_example.png
├── batch_generated_1.png         # Batch generation results
├── batch_generated_2.png
├── experiment_high_quality.png   # Parameter experiments
├── experiment_fast_generation.png
└── comparisons/                  # Side-by-side comparisons
    ├── before_after_1.png
    └── before_after_2.png
```

## File Naming Convention
- `{type}_{description}_{timestamp}.png`
- Examples:
  - `text2img_house_20241201_143022.png`
  - `img2img_sketch_to_photo_20241201_143022.png`
  - `batch_generated_house_style_20241201_143022.png`

## Organization Tips
- Use subdirectories for different projects
- Include timestamps for version control
- Add descriptive names for easy identification
- Consider using a naming convention that includes parameters used




