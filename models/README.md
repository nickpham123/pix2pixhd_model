# Models Directory

This directory stores downloaded pre-trained models and custom trained models.

## Purpose
- **Pre-trained Models**: Downloaded from Hugging Face (auto-populated)
- **Custom Models**: Models you've fine-tuned or trained yourself
- **Model Cache**: Cached model files for faster loading

## Auto-Generated Content
When you first run the model, it will automatically download and cache:
- `stable-diffusion-v1-5/` - Base Stable Diffusion model (~4GB)
- `sd-controlnet-canny/` - ControlNet model (~1.6GB)

## Custom Models
You can add your own trained models here:
```
models/
├── custom_model_v1/     # Your custom trained model
│   ├── model.safetensors
│   ├── config.json
│   └── scheduler_config.json
└── fine_tuned_house/    # Fine-tuned for house generation
    ├── model.safetensors
    └── config.json
```

## Model Loading
To use custom models, modify the model initialization:
```python
model = Pix2PixHDModel(
    model_name="./models/custom_model_v1",
    controlnet_name="lllyasviel/sd-controlnet-canny"
)
```

## Storage Requirements
- Base models: ~6GB total
- Each custom model: ~2-4GB
- Ensure sufficient disk space before downloading




