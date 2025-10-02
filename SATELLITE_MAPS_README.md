# 🛰️ Satellite Image Processing with Classic Pix2Pix

This project now includes **classic Pix2Pix architecture** specifically trained for satellite imagery processing!

## 🎯 **New Models Added:**

### **1. Classic Pix2Pix (huggan/pix2pix-maps)**
- **Purpose:** Convert satellite images ↔ street maps
- **Architecture:** Traditional Generator (U-Net) + Discriminator (PatchGAN)
- **Training:** Adversarial loss + reconstruction loss
- **Best for:** Map transformations, urban planning, navigation

### **2. Unified Image Processor**
- **Combines:** All models in one interface
- **Modes:** Style enhancement, map conversion, complete pipelines
- **Flexibility:** Choose the right tool for each task

## 🚀 **Quick Start:**

### **Install Additional Dependencies:**
```bash
pip install huggan
```

### **Basic Usage:**

#### **Satellite → Street Map:**
```bash
python satellite_map_converter.py --input "satellite.jpg" --mode satellite-to-map
```

#### **Style Enhancement:**
```bash
python unified_image_processor.py --input "satellite.jpg" --mode style --prompt "enhanced satellite imagery"
```

#### **Complete Pipeline:**
```bash
python unified_image_processor.py --input "satellite.jpg" --mode enhance-satellite
```

#### **Run All Demos:**
```bash
python demo_all_models.py
```

## 🎨 **Available Processing Modes:**

| Mode | Model Used | Best For | Command |
|------|------------|----------|---------|
| **style** | Stable Diffusion + ControlNet | Style transfer, enhancement | `--mode style` |
| **satellite-to-map** | Classic Pix2Pix | Convert satellite to street map | `--mode satellite-to-map` |
| **map-to-satellite** | Classic Pix2Pix | Convert street map to satellite | `--mode map-to-satellite` |
| **enhance-satellite** | Both models | Complete processing pipeline | `--mode enhance-satellite` |

## 🔧 **Model Comparison:**

### **Our Original Model (Stable Diffusion + ControlNet):**
- ✅ **Style transfer** - Artistic rendering, enhancement
- ✅ **Sketch to photo** - Convert drawings to realistic images
- ✅ **Quality improvement** - Sharper, clearer images
- ✅ **Flexible prompts** - Natural language descriptions

### **New Classic Pix2Pix (huggan/pix2pix-maps):**
- ✅ **Map conversion** - Satellite ↔ street maps
- ✅ **Structure preservation** - Maintains geographic features
- ✅ **Bidirectional** - Works both ways
- ✅ **Specialized training** - Optimized for map data

## 🛰️ **Perfect for Satellite Images:**

### **Enhancement:**
```bash
# Improve satellite image quality
python unified_image_processor.py \
  --input "satellite.jpg" \
  --mode style \
  --prompt "enhanced satellite imagery with improved contrast and clarity"
```

### **Map Creation:**
```bash
# Create readable street map from satellite
python unified_image_processor.py \
  --input "satellite.jpg" \
  --mode satellite-to-map
```

### **Complete Processing:**
```bash
# Full pipeline: satellite → street map → enhanced
python unified_image_processor.py \
  --input "satellite.jpg" \
  --mode enhance-satellite
```

## 📊 **Real-World Applications:**

### **Urban Planning:**
- Convert satellite data to readable maps
- Visualize development projects
- Create planning documents

### **Navigation:**
- Generate street maps from satellite imagery
- Create custom mapping applications
- Develop location-based services

### **Environmental Monitoring:**
- Enhance satellite imagery quality
- Create visualizations for reports
- Track changes over time

## 🎯 **Architecture Comparison:**

### **Classic Pix2Pix (What You Asked About):**
```
Input Image → Generator (U-Net) → Generated Image
                    ↓
              Discriminator (PatchGAN) → Real/Fake
```

### **Our Modern Approach:**
```
Input Image → Edge Detection → ControlNet → Stable Diffusion → Generated Image
```

**Both approaches are now available in this project!**

## 🚀 **Next Steps:**

1. **Try the demos:** `python demo_all_models.py`
2. **Process your satellite images:** Use the unified processor
3. **Compare results:** See which model works best for your use case
4. **Combine approaches:** Use both models in your pipeline

The project now gives you the **best of both worlds** - modern diffusion models for style and quality, plus classic Pix2Pix for specialized map transformations! 🎨🛰️
