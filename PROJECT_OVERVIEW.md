# Image Dehazing Project - Technical Overview

## What This Project Does

This project is a **web-based image dehazing application** that removes haze, fog, and atmospheric particles from photographs to reveal clearer, more detailed images. It's particularly useful for:

- **Outdoor photography** affected by weather conditions
- **Aerial/satellite imagery** with atmospheric interference
- **Surveillance and security** cameras in foggy conditions
- **Traffic monitoring** systems
- **Autonomous vehicles** vision enhancement

## How It Works

### The Problem
When light travels through the atmosphere, it gets scattered by particles (water droplets, dust, pollution), causing:
- **Reduced contrast** - distant objects appear faded
- **Color shift** - images look washed out or bluish
- **Loss of detail** - fine features become blurred

### The Solution - Two Complementary Algorithms

#### 1. **Dark Channel Prior (DCP) Algorithm**
**Based on:** He, Kaiming et al. (2011) - "Single Image Haze Removal Using Dark Channel Prior"

**Key Insight:** In most natural images (except sky regions), at least one color channel has very low intensity in local patches. This "dark channel" directly relates to haze density.

**Process:**
1. **Dark Channel Calculation**: For each pixel, find the minimum value across RGB channels in a local patch
2. **Atmospheric Light Estimation**: Identify the brightest pixels in the dark channel (these are the haziest regions)
3. **Transmission Map Estimation**: Calculate how much light is transmitted through haze at each pixel
4. **Transmission Refinement**: Use guided filtering to smooth the transmission map
5. **Image Recovery**: Reconstruct the clear image using the physical model: `J = (I - A) / t + A`
   - `J` = clear image
   - `I` = hazy image
   - `A` = atmospheric light
   - `t` = transmission map

**Strengths:**
- Works well for most outdoor scenes
- Handles varying haze density
- Preserves natural colors

#### 2. **Color Attenuation Prior (CAP) Algorithm**
**Based on:** Zhu, Qingsong et al. (2015) - "A Fast Single Image Haze Removal Algorithm Using Color Attenuation Prior"

**Key Insight:** Haze causes a linear relationship between image brightness, saturation, and depth. We can estimate depth (and thus haze) from color information.

**Process:**
1. **HSV Conversion**: Convert image to Hue-Saturation-Value color space
2. **Depth Map Estimation**: Use linear model: `D = θ₀ + θ₁·V + θ₂·S + ε`
   - `D` = depth map
   - `V` = brightness (Value channel)
   - `S` = saturation
   - `θ` = learned parameters from training data
3. **Local Minima Filtering**: Find local minima to refine depth map
4. **Guided Filtering**: Smooth the depth map while preserving edges
5. **Transmission Calculation**: Convert depth to transmission: `t = exp(-β·D)`
6. **Image Recovery**: Reconstruct clear image using transmission map

**Strengths:**
- Very fast computation
- Good for images with color information
- Handles uniform haze well

#### 3. **Combined Method**
- Averages both algorithms (60% DCP + 40% CAP)
- Leverages strengths of both approaches
- More robust across different image types

### Adaptive Processing

The system includes **intelligent parameter adaptation**:

- **Haze Level Detection**: Automatically estimates how hazy an image is
- **Parameter Adjustment**: 
  - Light haze → Conservative processing (preserves natural look)
  - Heavy haze → More aggressive processing (removes more haze)
- **Color Preservation**: Maintains original color characteristics to avoid artificial appearance

### Post-Processing Enhancement

**Subtle Enhancement** (optional):
- **CLAHE** (Contrast Limited Adaptive Histogram Equalization) - improves local contrast
- **Gamma Correction** - adjusts brightness curve
- **Color Space Processing** - works in LAB color space for better color preservation
- **Blending** - mixes enhanced result with original (70/30) to maintain natural appearance

## Technologies Used

### Core Technologies

1. **Python 3.7+**
   - Primary programming language
   - Cross-platform compatibility

2. **OpenCV (cv2)**
   - Image processing operations
   - Color space conversions (RGB, HSV, LAB)
   - Morphological operations (erosion, dilation)
   - CLAHE (Contrast Limited Adaptive Histogram Equalization)
   - Image filtering and transformations

3. **NumPy**
   - Multi-dimensional array operations
   - Mathematical computations
   - Efficient image data manipulation

4. **SciPy**
   - Signal processing (2D convolution for guided filtering)
   - Scientific computing functions

5. **Streamlit**
   - Web application framework
   - Interactive user interface
   - File upload handling
   - Real-time image display
   - Download functionality

6. **Pillow (PIL)**
   - Image format support (JPG, PNG, BMP)
   - Image I/O operations

### Algorithm Details

**Mathematical Foundations:**
- **Atmospheric Scattering Model**: `I(x) = J(x)·t(x) + A·(1 - t(x))`
  - Physical model of how light interacts with particles
- **Dark Channel Prior**: Statistical observation about natural images
- **Color Attenuation Prior**: Linear regression model for depth estimation
- **Guided Filtering**: Edge-preserving smoothing technique

**Key Parameters:**
- **Patch Size**: 15×15 pixels (for dark channel computation)
- **Omega (ω)**: 0.95 (controls haze removal strength)
- **Transmission Minimum (t_min)**: 0.1-0.2 (prevents over-enhancement)
- **Guided Filter Radius**: 60 pixels (for transmission refinement)
- **Beta (β)**: 0.9-1.2 (controls transmission decay in CAP)

## Project Structure

```
.
├── app.py                  # Main Streamlit web application
├── dehaze_improved.py      # Core dehazing algorithms
├── requirements.txt        # Python dependencies
├── README.md              # User guide
├── PROJECT_OVERVIEW.md    # This file - technical details
├── run.bat                # Windows startup script
└── run.sh                 # Linux/Mac startup script
```

## Performance Characteristics

- **Processing Speed**: 
  - Small images (< 1MP): < 1 second
  - Medium images (1-5MP): 1-5 seconds
  - Large images (> 5MP): 5-15 seconds

- **Memory Usage**: 
  - Approximately 3-4× image size in memory
  - Efficient NumPy array operations

- **Quality**: 
  - Works best on outdoor images with visible haze
  - Preserves natural colors and avoids artifacts
  - Adaptive to different haze levels

## Limitations & Considerations

1. **Works Best On:**
   - Outdoor scenes with visible haze/fog
   - Images with good color information
   - Medium to high resolution images

2. **May Not Work Well On:**
   - Indoor images (no haze to remove)
   - Images with heavy noise
   - Very low resolution images
   - Images with extreme color casts

3. **Processing Notes:**
   - Automatically detects if image is hazy
   - Skips aggressive processing for non-hazy images
   - Preserves original color characteristics

## Research Papers Referenced

1. **He, K., Sun, J., & Tang, X.** (2011). "Single image haze removal using dark channel prior." *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 33(12), 2341-2353.

2. **Zhu, Q., Mai, J., & Shao, L.** (2015). "A fast single image haze removal algorithm using color attenuation prior." *IEEE Transactions on Image Processing*, 24(11), 3522-3533.

3. **He, K., Sun, J., & Tang, X.** (2010). "Guided image filtering." *European Conference on Computer Vision*.

## Future Improvements

Potential enhancements:
- Deep learning-based dehazing (CNN/GAN models)
- Real-time video dehazing
- GPU acceleration for faster processing
- Batch processing for multiple images
- Advanced color correction options

