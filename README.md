# Image Dehazing Tool 🌫️

A modern, robust web application for removing haze and fog from images using advanced computer vision algorithms. This tool automatically detects haze levels and applies adaptive processing to produce natural, artifact-free results.

## ✨ Features

- **Dual Algorithm Support**: Combines Dark Channel Prior and Color Attenuation Prior methods
- **Adaptive Processing**: Automatically adjusts parameters based on haze level
- **Natural Results**: Preserves original colors and avoids over-processing
- **Web Interface**: Easy-to-use Streamlit web application
- **Image Upload**: Support for JPG, JPEG, PNG, and BMP formats
- **Smart Enhancement**: Optional subtle post-processing for better clarity
- **Download Results**: Save your dehazed images directly

## 🚀 Quick Start

### Installation

1. **Clone or download this repository**

2. **Install required packages:**
```bash
pip install -r requirements.txt
```

### Running the Application

**Option 1: Using Python command**
```bash
python -m streamlit run app.py
```

**Option 2: Using batch file (Windows)**
- Double-click `run.bat`

**Option 3: Using shell script (Linux/Mac)**
```bash
./run.sh
```

3. **Open your browser** and navigate to `http://localhost:8501`

4. **Upload a hazy image** and click "Dehaze Image"

## 📖 How to Use

1. **Upload an Image**: Click the upload area and select a hazy/foggy image
2. **Choose Method**: 
   - **Both (Recommended)**: Combines both algorithms for best results
   - **Dark Channel Prior**: Fast and effective for most images
   - **Color Attenuation Prior**: Good for specific haze conditions
3. **Configure Options**:
   - Enable/disable enhancement (recommended: ON)
   - Show/hide comparison view
   - Enable/disable download
4. **Process**: Click "Dehaze Image" button
5. **Download**: Save your result using the download button

## 🎯 How It Works

This application uses two state-of-the-art computer vision algorithms:

### Dark Channel Prior (DCP)
- Based on the observation that most natural images have dark pixels in local patches
- Estimates atmospheric light and transmission map
- Recovers clear image using physical scattering model
- **Best for**: General outdoor scenes with varying haze density

### Color Attenuation Prior (CAP)
- Uses color information (brightness and saturation) to estimate depth
- Fast linear model for depth estimation
- Converts depth to transmission for image recovery
- **Best for**: Images with good color information and uniform haze

### Combined Method
- Intelligently combines both algorithms (60% DCP + 40% CAP)
- Leverages strengths of both approaches
- Most robust across different image types

### Adaptive Processing
- **Automatic Haze Detection**: Estimates how hazy an image is
- **Parameter Adaptation**: 
  - Light haze → Conservative processing (natural look)
  - Heavy haze → More aggressive processing (better dehazing)
- **Color Preservation**: Maintains original color characteristics

## 💡 Tips for Best Results

✅ **Works Best With:**
- Outdoor images with visible haze/fog
- Medium to high resolution images
- Images with good color information
- Scenes with varying depth

⚠️ **May Not Work Well:**
- Indoor images (no haze to remove)
- Very low resolution images
- Images with extreme color casts
- Heavily compressed/artifacted images

## 🛠️ Technologies Used

- **Python 3.7+**: Core programming language
- **OpenCV**: Image processing and computer vision
- **NumPy**: Numerical computations and array operations
- **SciPy**: Scientific computing and signal processing
- **Streamlit**: Web application framework
- **Pillow**: Image format support

## 📚 Technical Details

For detailed technical information about:
- How the algorithms work
- Mathematical foundations
- Performance characteristics
- Research papers

See **[PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)**

## 📁 Project Structure

```
.
├── app.py                  # Main web application
├── dehaze_improved.py      # Core dehazing algorithms
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── PROJECT_OVERVIEW.md    # Technical documentation
├── run.bat                # Windows startup script
└── run.sh                 # Linux/Mac startup script
```

## 🔬 Research Papers

This implementation is based on:

1. **He, K., Sun, J., & Tang, X.** (2011). "Single image haze removal using dark channel prior." *IEEE TPAMI*

2. **Zhu, Q., Mai, J., & Shao, L.** (2015). "A fast single image haze removal algorithm using color attenuation prior." *IEEE TIP*

## 📝 Requirements

- Python 3.7 or higher
- See `requirements.txt` for package versions

## 🐛 Troubleshooting

**Issue: Can't run streamlit command**
- Solution: Use `python -m streamlit run app.py` instead

**Issue: Image looks worse after dehazing**
- The algorithm automatically detects haze level
- For non-hazy images, it applies minimal processing
- Try disabling enhancement if results look unnatural

**Issue: Processing is slow**
- Large images (> 5MP) take longer
- Consider resizing very large images first

## 📄 License

This project is open source and available for educational and research purposes.

## 🙏 Acknowledgments

- Dark Channel Prior: He, Kaiming, Jian Sun, and Xiaoou Tang (2011)
- Color Attenuation Prior: Zhu, Qingsong, Jiaming Mai, and Ling Shao (2015)

---

**Made with ❤️ for clear, beautiful images**
