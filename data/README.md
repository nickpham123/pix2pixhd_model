# Data Directory

This directory is for storing datasets and training data for Pix2PixHD models.

## Purpose
- **Training Datasets**: Paired image datasets for training custom Pix2PixHD models
- **Input Images**: Sample images for testing and inference
- **Reference Images**: Target images for comparison

## Expected Structure
```
data/
├── train/
│   ├── input/          # Input images (e.g., sketches, low-res images)
│   └── target/         # Target images (e.g., high-res, realistic images)
├── test/
│   ├── input/          # Test input images
│   └── target/         # Test target images
└── samples/            # Sample images for quick testing
```

## Common Datasets
- **Facades**: Building facade sketches to photos
- **Maps**: Satellite to aerial view translation
- **Edges2shoes**: Shoe outlines to photos
- **Cityscapes**: Street scenes and segmentation

## Notes
- Images should be paired (input and target should correspond)
- Recommended size: 512x512 or 1024x1024 pixels
- Supported formats: PNG, JPG, JPEG
- For training, you'll need thousands of paired images


