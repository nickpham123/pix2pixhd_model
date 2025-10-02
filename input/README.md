# Input Directory

This directory is for storing input images that you want to process with the Pix2PixHD model.

## Purpose
- **Source Images**: Images you want to transform or use as input
- **Sketches**: Hand-drawn sketches to convert to photos
- **Reference Images**: Images to use as style references
- **Test Images**: Sample images for testing the model

## Supported Formats
- PNG (recommended for sketches with transparency)
- JPG/JPEG (good for photos)
- All standard image formats supported by PIL

## Recommended Sizes
- **512x512**: Standard size, good balance of quality and speed
- **1024x1024**: Higher quality, slower generation
- **256x256**: Faster generation, lower quality

## Example Input Types

### Sketches
- Simple line drawings
- Architectural sketches
- Hand-drawn concepts
- Wireframes

### Photos
- Low-resolution images to enhance
- Images to apply style transfer
- Photos to modify or transform

### Edge Maps
- Canny edge detection results
- Sobel edge maps
- Custom edge representations

## Tips
- Use high-contrast images for better ControlNet results
- Ensure images are well-lit and clear
- For sketches, use black lines on white background
- Save as PNG for best quality preservation




