"""
Image Dehazing Web Application
A modern web interface for uploading and dehazing images
"""

import os
import tempfile
from pathlib import Path
from collections import Counter
from typing import Dict, Tuple, Optional
import csv
import io
import time
import zipfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

try:
    import pandas as pd  # type: ignore[import]

    _PANDAS_AVAILABLE = True
except Exception:
    pd = None  # type: ignore[assignment]
    _PANDAS_AVAILABLE = False

from dehaze_improved import dehaze_image

# Optional: YOLO object detection via ultralytics
try:
    from ultralytics import YOLO

    _YOLO_AVAILABLE = True
except Exception:
    YOLO = None  # type: ignore
    _YOLO_AVAILABLE = False


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _ensure_project_folders() -> Dict[str, Path]:
    base_dir = Path(__file__).parent
    paths = {
        "dataset_root": base_dir / "dataset",
        "dataset_hazy": base_dir / "dataset" / "hazy",
        "dataset_dehazed": base_dir / "dataset" / "dehazed",
        "evaluation": base_dir / "evaluation",
        "results": base_dir / "results",
        "results_detection": base_dir / "results" / "detection",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def _list_images(folder: Path):
    if not folder.exists() or not folder.is_dir():
        return []
    return [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]


def _save_dataset_pair(
    original_rgb: np.ndarray,
    dehazed_img: np.ndarray,
    uploaded_name: str,
    method_label: str,
) -> None:
    """
    Save the current hazy input and dehazed output as a dataset pair.

    This writes into:
        dataset/hazy
        dataset/dehazed
    next to this script, using a filename based on the uploaded name + method.
    """
    try:
        base_dir = Path(__file__).parent
        hazy_dir = base_dir / "dataset" / "hazy"
        clear_dir = base_dir / "dataset" / "dehazed"
        hazy_dir.mkdir(parents=True, exist_ok=True)
        clear_dir.mkdir(parents=True, exist_ok=True)

        stem = Path(uploaded_name).stem or "image"
        filename = f"{stem}_{method_label}.png"

        # Save original (hazy) image
        if original_rgb.dtype != np.uint8:
            hazy_uint8 = np.clip(original_rgb, 0, 255).astype(np.uint8)
        else:
            hazy_uint8 = original_rgb
        Image.fromarray(hazy_uint8).save(hazy_dir / filename)

        # Save dehazed (clear) image
        if dehazed_img.dtype != np.uint8:
            clear_uint8 = (np.clip(dehazed_img, 0.0, 1.0) * 255).astype(np.uint8)
        else:
            clear_uint8 = dehazed_img
        Image.fromarray(clear_uint8).save(clear_dir / filename)
    except Exception:
        # Saving is best-effort only; never break the app on failure.
        pass


def _extract_zip_to_dataset_hazy(zip_bytes: bytes, overwrite: bool = False) -> Tuple[int, int]:
    """
    Extract images from a ZIP into dataset/hazy.
    Returns: (images_added, images_skipped)
    """
    paths = _ensure_project_folders()
    hazy_dir = paths["dataset_hazy"]

    added = 0
    skipped = 0
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            if not name:
                continue
            suffix = Path(name).suffix.lower()
            if suffix not in IMAGE_EXTS:
                skipped += 1
                continue

            target = hazy_dir / name
            if target.exists() and not overwrite:
                skipped += 1
                continue

            try:
                data = zf.read(info)
                # Validate image bytes via OpenCV decode
                file_bytes = np.asarray(bytearray(data), dtype=np.uint8)
                img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                if img_bgr is None:
                    skipped += 1
                    continue
                # Save exactly as bytes if possible, otherwise re-encode
                with open(target, "wb") as f:
                    f.write(data)
                added += 1
            except Exception:
                skipped += 1

    return added, skipped


def _process_dataset_folder(
    method_code: str,
    enhance: bool,
    overwrite: bool = False,
) -> Tuple[int, int, list[dict]]:
    """
    Process all images in dataset/hazy into dataset/dehazed using existing dehazing.
    Returns: (processed_count, skipped_count, records)
    """
    paths = _ensure_project_folders()
    hazy_dir = paths["dataset_hazy"]
    dehazed_dir = paths["dataset_dehazed"]

    processed = 0
    skipped = 0
    records: list[dict] = []

    hazy_files = sorted([p for p in hazy_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    for hazy_path in hazy_files:
        out_path = dehazed_dir / hazy_path.name
        if out_path.exists() and not overwrite:
            skipped += 1
            continue

        hazy_bgr = cv2.imread(str(hazy_path))
        if hazy_bgr is None:
            skipped += 1
            continue

        hazy_rgb = cv2.cvtColor(hazy_bgr, cv2.COLOR_BGR2RGB)
        h, w = hazy_rgb.shape[:2]

        t0 = time.time()
        try:
            results = dehaze_image(hazy_rgb, method=method_code, enhance=enhance, return_details=False)
            if method_code == "both":
                dehazed01 = results.get("combined")
            elif method_code == "dcp":
                dehazed01 = results.get("dcp")
            else:
                dehazed01 = results.get("cap")
            if dehazed01 is None:
                skipped += 1
                continue
        except Exception:
            skipped += 1
            continue
        elapsed = time.time() - t0

        # Save dehazed output with same filename
        try:
            dehazed_uint8 = (np.clip(dehazed01, 0.0, 1.0) * 255).astype(np.uint8)
            Image.fromarray(dehazed_uint8).save(out_path)
        except Exception:
            skipped += 1
            continue

        # Metrics
        try:
            hazy_gray = cv2.cvtColor(hazy_rgb, cv2.COLOR_RGB2GRAY)
            dehazed_gray = cv2.cvtColor(dehazed_uint8, cv2.COLOR_RGB2GRAY)
            b_before, c_before, e_before = _compute_gray_metrics(hazy_gray)
            b_after, c_after, e_after = _compute_gray_metrics(dehazed_gray)
        except Exception:
            b_before = c_before = e_before = float("nan")
            b_after = c_after = e_after = float("nan")

        records.append(
            {
                "filename": hazy_path.name,
                "width": int(w),
                "height": int(h),
                "contrast_before": c_before,
                "contrast_after": c_after,
                "brightness_before": b_before,
                "brightness_after": b_after,
                "edge_strength_before": e_before,
                "edge_strength_after": e_after,
                "processing_time_sec": float(elapsed),
                "method": method_code,
            }
        )
        processed += 1

    return processed, skipped, records


def _merge_drive_links_into_excel(eval_dir: Path) -> None:
    """
    Merge manual Google Drive links from evaluation/drive_links.csv
    into evaluation/dataset_metrics.xlsx and save as
    evaluation/dataset_metrics_with_links.xlsx.

    - drive_links.csv columns:
        filename, before_link, after_link, comparison_link
    - dataset_metrics.xlsx must contain a 'filename' column.
    - Creates Excel HYPERLINK formulas with friendly text:
        Open Before, Open After, Open Comparison
    """
    if not _PANDAS_AVAILABLE:
        return

    metrics_xlsx = eval_dir / "dataset_metrics.xlsx"
    links_csv = eval_dir / "drive_links.csv"
    out_xlsx = eval_dir / "dataset_metrics_with_links.xlsx"

    if not metrics_xlsx.exists() or not links_csv.exists():
        return

    try:
        df_metrics = pd.read_excel(metrics_xlsx)
        df_links = pd.read_csv(links_csv)
        if "filename" not in df_metrics.columns or "filename" not in df_links.columns:
            return

        merged = df_metrics.merge(df_links, on="filename", how="left")

        def _make_link(val: object, label: str) -> str:
            if isinstance(val, str) and val.strip():
                # Excel HYPERLINK formula
                return f'=HYPERLINK("{val}","{label}")'
            return ""

        if "before_link" in merged.columns:
            merged["before_link"] = merged["before_link"].apply(
                lambda v: _make_link(v, "Open Before")
            )
        if "after_link" in merged.columns:
            merged["after_link"] = merged["after_link"].apply(
                lambda v: _make_link(v, "Open After")
            )
        if "comparison_link" in merged.columns:
            merged["comparison_link"] = merged["comparison_link"].apply(
                lambda v: _make_link(v, "Open Comparison")
            )

        merged.to_excel(out_xlsx, index=False)
    except Exception:
        # Link integration is additive and must never break exports.
        return


def _compute_gray_metrics(gray: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute brightness, contrast and edge strength for a grayscale image.

    - Brightness: mean intensity
    - Contrast: standard deviation
    - Edge strength: variance of Laplacian
    """
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    edge_strength = float(lap.var())
    return brightness, contrast, edge_strength


@st.cache_resource(show_spinner=False)
def load_yolo_model() -> Optional["YOLO"]:
    """Load YOLOv8 model once for object detection."""
    if not _YOLO_AVAILABLE:
        return None
    try:
        # Uses the default lightweight YOLOv8n model
        return YOLO("yolov8n.pt")  # type: ignore[arg-type]
    except Exception:
        return None


def run_object_detection(
    rgb_image_uint8: np.ndarray, conf: float = 0.25, iou: float = 0.45
) -> Tuple[Optional[np.ndarray], Dict[str, int]]:
    """
    Run YOLO object detection on an RGB uint8 image.

    Returns:
        annotated_rgb: image with boxes drawn (RGB uint8) or None on failure
        stats: mapping from class name to count
    """
    if not _YOLO_AVAILABLE:
        return None, {}

    model = load_yolo_model()
    if model is None:
        return None, {}

    results = model(rgb_image_uint8, verbose=False, conf=conf, iou=iou)
    if not results:
        return None, {}

    result = results[0]
    annotated_bgr = result.plot()  # returns BGR
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    stats: Dict[str, int] = {}
    if result.boxes is not None and hasattr(result, "names"):
        names = result.names  # type: ignore[assignment]
        classes = result.boxes.cls.cpu().numpy().astype(int)
        for cls_id in classes:
            cls_int = int(cls_id)
            if isinstance(names, dict):
                cls_name = names.get(cls_int, str(cls_int))
            elif isinstance(names, (list, tuple)):
                cls_name = names[cls_int] if 0 <= cls_int < len(names) else str(cls_int)
            else:
                cls_name = str(cls_int)
            stats[cls_name] = stats.get(cls_name, 0) + 1

    return annotated_rgb, stats

# Helper functions for visualizations
def create_transmission_histogram(transmission_map, title="Transmission Map Distribution"):
    """Create histogram of transmission values"""
    t_flat = transmission_map.flatten()
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=t_flat,
        nbinsx=50,
        name="Transmission",
        marker_color='rgba(55, 128, 191, 0.7)',
        hovertemplate='Transmission: %{x:.3f}<br>Count: %{y}<extra></extra>'
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Transmission Value (0 = opaque, 1 = transparent)",
        yaxis_title="Pixel Count",
        template="plotly_white",
        height=300
    )
    return fig

def create_atmospheric_light_chart(A, title="Atmospheric Light Estimation"):
    """Create bar chart for atmospheric light RGB values"""
    fig = go.Figure(data=[
        go.Bar(
            x=['Red', 'Green', 'Blue'],
            y=[A[0], A[1], A[2]],
            marker_color=['rgba(255, 0, 0, 0.7)', 'rgba(0, 255, 0, 0.7)', 'rgba(0, 0, 255, 0.7)'],
            text=[f'{A[0]:.3f}', f'{A[1]:.3f}', f'{A[2]:.3f}'],
            textposition='auto',
        )
    ])
    fig.update_layout(
        title=title,
        yaxis_title="Intensity (0-1)",
        yaxis_range=[0, 1],
        template="plotly_white",
        height=300
    )
    return fig

def create_depth_histogram(depth_map, title="Depth Map Distribution"):
    """Create histogram of depth values"""
    d_flat = depth_map.flatten()
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=d_flat,
        nbinsx=50,
        name="Depth",
        marker_color='rgba(255, 165, 0, 0.7)',
        hovertemplate='Depth: %{x:.3f}<br>Count: %{y}<extra></extra>'
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Depth Value",
        yaxis_title="Pixel Count",
        template="plotly_white",
        height=300
    )
    return fig

def create_comparison_metrics(original_img, dehazed_img):
    """Create comparison metrics visualization"""
    # Calculate metrics
    orig_gray = cv2.cvtColor(original_img, cv2.COLOR_RGB2GRAY) if len(original_img.shape) == 3 else original_img
    dehz_gray = cv2.cvtColor((dehazed_img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) if len(dehazed_img.shape) == 3 else (dehazed_img * 255).astype(np.uint8)
    
    orig_mean = np.mean(orig_gray)
    dehz_mean = np.mean(dehz_gray)
    orig_std = np.std(orig_gray)
    dehz_std = np.std(dehz_gray)
    orig_contrast = np.std(orig_gray)
    dehz_contrast = np.std(dehz_gray)
    
    metrics = ['Mean Brightness', 'Standard Deviation', 'Contrast']
    original_vals = [orig_mean/255, orig_std/255, orig_contrast/255]
    dehazed_vals = [dehz_mean/255, dehz_std/255, dehz_contrast/255]
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name='Original',
        x=metrics,
        y=original_vals,
        marker_color='rgba(150, 150, 150, 0.7)'
    ))
    fig.add_trace(go.Bar(
        name='Dehazed',
        x=metrics,
        y=dehazed_vals,
        marker_color='rgba(55, 128, 191, 0.7)'
    ))
    fig.update_layout(
        title="Image Quality Metrics Comparison",
        yaxis_title="Normalized Value",
        barmode='group',
        template="plotly_white",
        height=350
    )
    return fig

def create_haze_level_gauge(haze_level):
    """Create gauge chart for haze level"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=haze_level * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Haze Level (%)"},
        delta={'reference': 50},
        gauge={
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 30], 'color': "lightgreen"},
                {'range': [30, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    fig.update_layout(height=250, template="plotly_white")
    return fig

# Page configuration
st.set_page_config(
    page_title="Image Dehazing Tool",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
        padding: 0.5rem 1rem;
        border-radius: 0.5rem;
    }
    .stButton>button:hover {
        background-color: #1565a0;
    }
    .section-header {
        font-size: 1.4rem;
        font-weight: 600;
        margin-top: 2rem;
        margin-bottom: 0.5rem;
        color: #1f2933;
    }
    .section-subtitle {
        color: #6b7280;
        margin-bottom: 1.2rem;
    }
    .dataset-card {
        padding: 0.75rem 0.9rem;
        border-radius: 0.75rem;
        border: 1px solid rgba(148, 163, 184, 0.35);
        background: rgba(15, 23, 42, 0.02);
        margin-bottom: 0.75rem;
    }
    .dataset-card h4 {
        margin-top: 0;
        margin-bottom: 0.3rem;
        font-size: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🌫️ Image Dehazing Tool</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload a hazy image and get a clear, dehazed result</p>', unsafe_allow_html=True)

# Sidebar
st.sidebar.header("⚙️ Settings")

# Method selection
method = st.sidebar.radio(
    "Dehazing Method",
    ["Both (Recommended)", "Dark Channel Prior", "Color Attenuation Prior"],
    help="Both methods combined usually gives the best results"
)

# Enhancement options
enhance = st.sidebar.checkbox(
    "Apply Enhancement",
    value=True,
    help="Apply post-processing for better clarity"
)

# Advanced options
with st.sidebar.expander("📊 Advanced Options"):
    show_comparison = st.checkbox("Show Before/After Comparison", value=True)
    show_parameters = st.checkbox("Show Processing Parameters", value=True)
    show_intermediates = st.checkbox("Show Intermediate Results", value=True)
    download_result = st.checkbox("Enable Download", value=True)

# Dataset processing (batch)
with st.sidebar.expander("📦 Dataset Processing", expanded=False):
    _ensure_project_folders()
    st.caption("Batch process hazy datasets from `dataset/hazy` or upload a ZIP.")

    zip_file = st.file_uploader(
        "Upload hazy dataset ZIP",
        type=["zip"],
        help="ZIP should contain hazy images (jpg/png/bmp/tiff). Non-image files are ignored.",
        key="dataset_zip_uploader",
    )
    overwrite_zip = st.checkbox("Overwrite existing hazy images", value=False, key="overwrite_zip")
    if zip_file is not None and st.button("Extract ZIP → dataset/hazy", key="extract_zip_btn"):
        added, skipped = _extract_zip_to_dataset_hazy(zip_file.read(), overwrite=overwrite_zip)
        st.success(f"Extracted {added} images. Skipped {skipped}.")

    overwrite_outputs = st.checkbox("Overwrite existing dehazed outputs", value=False, key="overwrite_outputs")
    if st.button("Process Dataset", type="primary", key="process_dataset_btn"):
        method_map = {
            "Both (Recommended)": "both",
            "Dark Channel Prior": "dcp",
            "Color Attenuation Prior": "cap",
        }
        method_code = method_map.get(method, "both")

        processed, skipped, records = _process_dataset_folder(
            method_code=method_code,
            enhance=enhance,
            overwrite=overwrite_outputs,
        )

        # Save evaluation results automatically
        paths = _ensure_project_folders()
        eval_dir = paths["evaluation"]
        csv_path = eval_dir / "dataset_metrics.csv"
        xlsx_path = eval_dir / "dataset_metrics.xlsx"

        if records:
            # CSV (always)
            try:
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
                    writer.writeheader()
                    writer.writerows(records)
            except Exception:
                pass

            # Excel (best effort; requires openpyxl)
            if _PANDAS_AVAILABLE:
                try:
                    df = pd.DataFrame.from_records(records)
                    df.to_excel(xlsx_path, index=False)
                except Exception:
                    pass

            st.session_state["dataset_last_run"] = {
                "processed": processed,
                "skipped": skipped,
                "records_count": len(records),
                "csv_path": str(csv_path),
                "xlsx_path": str(xlsx_path),
            }

        # Always try to generate the Excel-with-links variant if possible.
        # This lets you edit drive_links.csv later and just click "Process Dataset"
        # again without needing new records.
        if _PANDAS_AVAILABLE:
            _merge_drive_links_into_excel(eval_dir)

        st.success(f"Processed {processed} images. Skipped {skipped}.")

    last = st.session_state.get("dataset_last_run")
    if last:
        st.markdown("**Last run:**")
        st.write(
            f"- Processed: **{last['processed']}**\n"
            f"- Skipped: **{last['skipped']}**\n"
            f"- Metrics rows: **{last['records_count']}**\n"
            f"- Saved: `evaluation/dataset_metrics.csv`"
            + ("" if not _PANDAS_AVAILABLE else " and `evaluation/dataset_metrics.xlsx`")
        )

# Main workflow section header
st.markdown("<div class='section-header'>Step 1 – Upload a hazy image</div>", unsafe_allow_html=True)
st.markdown(
    "<p class='section-subtitle'>Configure the method and options in the sidebar, "
    "then click <strong>Dehaze Image</strong> to see the results and analysis.</p>",
    unsafe_allow_html=True,
)

# File uploader
uploaded_file = st.file_uploader(
    "📤 Upload an Image",
    type=["jpg", "jpeg", "png", "bmp"],
    help="Supported formats: JPG, JPEG, PNG, BMP"
)

if uploaded_file is not None:
    # Read image
    image_bytes = uploaded_file.read()
    image = Image.open(io.BytesIO(image_bytes))
    
    # Convert PIL to numpy array (RGB)
    img_array = np.array(image.convert('RGB'))
    
    # Resize very large images for faster processing (maintain aspect ratio)
    max_dimension = 2000  # Maximum width or height
    h, w = img_array.shape[:2]
    if max(h, w) > max_dimension:
        if h > w:
            new_h, new_w = max_dimension, int(w * max_dimension / h)
        else:
            new_h, new_w = int(h * max_dimension / w), max_dimension
        img_array = cv2.resize(img_array, (new_w, new_h), interpolation=cv2.INTER_AREA)
        st.info(f"⚠️ Image resized to {new_w}×{new_h} for faster processing")
    
    # Display original and results area
    st.markdown("<div class='section-header'>Step 2 – Inspect dehazing results</div>", unsafe_allow_html=True)
    st.markdown(
        "<p class='section-subtitle'>The left panel shows your uploaded hazy image; "
        "the right panel will show the dehazed output and analysis once processing completes.</p>",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("📷 Original (Hazy) Image")
        st.image(img_array, use_container_width=True, channels="RGB")
    
    # Process button (persistent state so results stay visible when toggling checkboxes)
    if "run_dehaze" not in st.session_state:
        st.session_state["run_dehaze"] = False

    if st.button("🚀 Dehaze Image", type="primary"):
        st.session_state["run_dehaze"] = True

    if st.session_state["run_dehaze"]:
        results = None
        error_msg = None
        method_code = None
        chart_counter = 0  # Counter for unique chart keys
        
        try:
            # Convert method name
            method_map = {
                "Both (Recommended)": "both",
                "Dark Channel Prior": "dcp",
                "Color Attenuation Prior": "cap"
            }
            method_code = method_map[method]
            
            # Show progress
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            status_text.text("Initializing dehazing algorithms...")
            progress_bar.progress(10)
            
            # Dehaze image
            status_text.text("Processing image (this may take 10-30 seconds for large images)...")
            progress_bar.progress(30)
            
            # Process with timeout protection
            import time
            start_time = time.time()
            
            # Get results with details
            results, params, intermediates = dehaze_image(
                img_array, 
                method=method_code, 
                enhance=enhance,
                return_details=True
            )
            
            elapsed = time.time() - start_time
            
            progress_bar.progress(90)
            status_text.text("Finalizing results...")
            progress_bar.progress(100)
            status_text.empty()
            progress_bar.empty()
            
            # Verify results
            if not results or len(results) == 0:
                error_msg = "Processing completed but no results returned. Please try again."
            
            # Store processing info
            processing_info = {
                'elapsed_time': elapsed,
                'image_size': f"{img_array.shape[1]}×{img_array.shape[0]}",
                'method': method_code
            }
            
        except Exception as e:
            error_msg = str(e)
            import traceback
            error_details = traceback.format_exc()
        
        # Handle errors
        if error_msg:
            st.error(f"❌ Error processing image: {error_msg}")
            st.error("Please try with a different image or method.")
            with st.expander("Technical Details"):
                if 'error_details' in locals():
                    st.code(error_details)
            st.stop()

        # Display results
        if results and method_code:
            with col2:
                if method_code == "both":
                    if 'combined' not in results:
                        st.error("Error: Combined result not available. Trying individual methods...")
                        if 'dcp' in results:
                            result_img = results['dcp']
                            st.subheader("✨ Dehazed Result (Dark Channel Prior)")
                        elif 'cap' in results:
                            result_img = results['cap']
                            st.subheader("✨ Dehazed Result (Color Attenuation Prior)")
                        else:
                            st.error("No results available. Please try again.")
                            st.stop()
                    else:
                        st.subheader("✨ Dehazed Result (Combined)")
                        result_img = results['combined']

                    # Save this pair into the dataset_samples folders (real dataset logging)
                    _save_dataset_pair(
                        original_rgb=img_array,
                        dehazed_img=result_img,
                        uploaded_name=uploaded_file.name,
                        method_label=method_code,
                    )

                    st.image(result_img, use_container_width=True, channels="RGB")

                    # Object detection on combined dehazed result
                    run_det_both = st.checkbox(
                        "🔍 Run object detection on dehazed image",
                        value=False,
                        key="det_both",
                    )
                    if run_det_both:
                        if not _YOLO_AVAILABLE:
                            st.warning(
                                "YOLO / `ultralytics` is not installed. "
                                "Install it with: python -m pip install --user ultralytics"
                            )
                        else:
                            target = st.radio(
                                "Detection source",
                                ["Dehazed image", "Original hazy image"],
                                index=0,
                                horizontal=True,
                                key="det_src_both",
                            )
                            det_img_src = (
                                result_img if target == "Dehazed image" else img_array
                            )
                            # Ensure uint8 RGB
                            if det_img_src.dtype != np.uint8:
                                det_img_uint8 = (
                                    np.clip(det_img_src, 0.0, 1.0) * 255
                                ).astype(np.uint8)
                            else:
                                det_img_uint8 = det_img_src

                            conf = st.slider(
                                "Detection confidence",
                                0.05,
                                0.8,
                                0.20,
                                0.05,
                                key="det_conf_both",
                            )
                            iou = st.slider(
                                "IoU threshold",
                                0.1,
                                0.9,
                                0.45,
                                0.05,
                                key="det_iou_both",
                            )

                            annotated, stats = run_object_detection(
                                det_img_uint8, conf=conf, iou=iou
                            )
                            if annotated is None:
                                st.error(
                                    "Detection failed or model could not be loaded."
                                )
                            else:
                                st.image(
                                    annotated,
                                    use_container_width=True,
                                    channels="RGB",
                                    caption="Detected objects",
                                )
                            if stats:
                                st.write("**Detected objects (class : count):**")
                                st.write(stats)
                            else:
                                st.info(
                                    "No objects detected with the current thresholds."
                                )
                    
                    # Download button
                    if download_result:
                        result_uint8 = (result_img * 255).astype(np.uint8)
                        result_pil = Image.fromarray(result_uint8)
                        buf = io.BytesIO()
                        result_pil.save(buf, format='PNG')
                        buf.seek(0)
                        st.download_button(
                            label="📥 Download Dehazed Image",
                            data=buf,
                            file_name="dehazed_image.png",
                            mime="image/png"
                        )
                    
                    # Show comparison (original 2-panel layout)
                    if show_comparison:
                        st.markdown("---")
                        st.subheader("📊 Visual Comparison")
                        comparison_col1, comparison_col2 = st.columns(2)
                        with comparison_col1:
                            st.caption("**Original (Hazy) Image**")
                            st.image(img_array, use_container_width=True, channels="RGB")
                        with comparison_col2:
                            st.caption("**Dehazed Result**")
                            st.image(result_img, use_container_width=True, channels="RGB")
                    
                    # Show individual methods
                    with st.expander("🔍 View Individual Methods"):
                        method_col1, method_col2 = st.columns(2)
                        with method_col1:
                            st.caption("Dark Channel Prior")
                            st.image(results['dcp'], use_container_width=True, channels="RGB")
                        with method_col2:
                            st.caption("Color Attenuation Prior")
                            st.image(results['cap'], use_container_width=True, channels="RGB")
                
                # Display Processing Parameters and Intermediate Results
                if show_parameters or show_intermediates:
                    st.markdown("---")
                    st.subheader("🔬 Processing Details")
                    
                    # Processing Info
                    if 'processing_info' in locals():
                        info_col1, info_col2, info_col3 = st.columns(3)
                        with info_col1:
                            st.metric("Processing Time", f"{elapsed:.2f}s")
                        with info_col2:
                            st.metric("Image Size", processing_info['image_size'])
                        with info_col3:
                            st.metric("Method", processing_info['method'].upper())
                    
                    # Parameters Section
                    if show_parameters and params:
                        st.markdown("### 📊 Processing Parameters")
                        
                        if method_code in ['dcp', 'both'] and 'dcp' in params:
                            with st.expander("🌫️ Dark Channel Prior (DCP) Algorithm - Detailed Analysis", expanded=True):
                                dcp_p = params['dcp']
                                
                                # Haze Level Visualization
                                st.markdown("#### 📈 Haze Level Detection")
                                st.markdown("""
                                **Explanation:** The algorithm automatically detects the haze level in the image by analyzing 
                                the dark channel and contrast. This determines how aggressive the dehazing should be.
                                - **Light Haze (< 0.3):** Conservative processing to preserve natural appearance
                                - **Medium Haze (0.3-0.7):** Standard processing
                                - **Heavy Haze (> 0.7):** More aggressive processing for better haze removal
                                """)
                                haze_level = dcp_p.get('haze_level', 0)
                                haze_col1, haze_col2 = st.columns([1, 2])
                                with haze_col1:
                                    st.metric("Detected Haze Level", f"{haze_level:.3f}", 
                                            delta=f"{'Light' if haze_level < 0.3 else 'Medium' if haze_level < 0.7 else 'Heavy'} Haze",
                                            delta_color="off")
                                with haze_col2:
                                    fig_gauge = create_haze_level_gauge(haze_level)
                                    chart_counter += 1
                                    st.plotly_chart(fig_gauge, use_container_width=True, key=f"chart_{chart_counter}_haze_gauge_dcp_both")
                                
                                st.markdown("---")
                                
                                # Atmospheric Light Visualization
                                st.markdown("#### 🌅 Atmospheric Light Estimation")
                                st.markdown("""
                                **Explanation:** Atmospheric light (A) represents the color of the haze itself - typically 
                                the brightest pixels in the haziest regions. It's estimated from the top 0.1% brightest pixels 
                                in the dark channel. This value is crucial for image recovery.
                                """)
                                A = dcp_p.get('atmospheric_light', [0, 0, 0])
                                atm_col1, atm_col2 = st.columns([1, 2])
                                with atm_col1:
                                    st.write("**RGB Values:**")
                                    st.write(f"🔴 Red: **{A[0]:.3f}**")
                                    st.write(f"🟢 Green: **{A[1]:.3f}**")
                                    st.write(f"🔵 Blue: **{A[2]:.3f}**")
                                    st.caption("Values range from 0 (dark) to 1 (bright)")
                                with atm_col2:
                                    fig_atm = create_atmospheric_light_chart(A, "Atmospheric Light RGB Components")
                                    chart_counter += 1
                                    st.plotly_chart(fig_atm, use_container_width=True, key=f"chart_{chart_counter}_atm_dcp_both")
                                
                                st.markdown("---")
                                
                                # Algorithm Parameters
                                st.markdown("#### ⚙️ Algorithm Parameters")
                                st.markdown("""
                                **Explanation:** These parameters control how the DCP algorithm processes the image:
                                - **Omega (ω):** Controls haze removal strength (0.85-0.98, higher = more aggressive)
                                - **Transmission Min (t_min):** Minimum transmission value to prevent over-enhancement
                                - **Patch Size:** Size of local neighborhood for dark channel computation (15×15 pixels)
                                - **Refinement:** Whether guided filtering is applied to smooth the transmission map
                                """)
                                param_col1, param_col2, param_col3, param_col4 = st.columns(4)
                                with param_col1:
                                    st.metric("Omega (ω)", f"{dcp_p.get('omega', 0):.3f}")
                                with param_col2:
                                    st.metric("Transmission Min", f"{dcp_p.get('t_min', 0):.3f}")
                                with param_col3:
                                    st.metric("Patch Size", f"{dcp_p.get('patch_size', 0)}×{dcp_p.get('patch_size', 0)}")
                                with param_col4:
                                    st.metric("Refinement", "✓ Yes" if dcp_p.get('refine', False) else "✗ No")
                                
                                st.markdown("---")
                                
                                # Transmission Statistics with Graph
                                st.markdown("#### 📊 Transmission Map Statistics")
                                st.markdown("""
                                **Explanation:** The transmission map (t) indicates how much light passes through haze at each pixel.
                                Values range from 0 (completely opaque/hazy) to 1 (completely transparent/clear). 
                                Lower values indicate more haze, higher values indicate clearer regions.
                                """)
                                
                                if 'dcp' in intermediates and 'transmission_refined' in intermediates['dcp']:
                                    trans_map = intermediates['dcp']['transmission_refined']
                                    trans_col1, trans_col2 = st.columns([1, 2])
                                    with trans_col1:
                                        st.metric("Mean Transmission", f"{dcp_p.get('mean_transmission', 0):.3f}")
                                        st.metric("Min Transmission", f"{dcp_p.get('min_transmission', 0):.3f}")
                                        st.metric("Max Transmission", f"{dcp_p.get('max_transmission', 0):.3f}")
                                        st.caption("Higher mean = less overall haze")
                                    with trans_col2:
                                        fig_trans = create_transmission_histogram(trans_map, "Transmission Map Distribution")
                                        chart_counter += 1
                                        st.plotly_chart(fig_trans, use_container_width=True, key=f"chart_{chart_counter}_trans_dcp_both")
                                else:
                                    trans_col1, trans_col2, trans_col3 = st.columns(3)
                                    with trans_col1:
                                        st.metric("Mean", f"{dcp_p.get('mean_transmission', 0):.3f}")
                                    with trans_col2:
                                        st.metric("Min", f"{dcp_p.get('min_transmission', 0):.3f}")
                                    with trans_col3:
                                        st.metric("Max", f"{dcp_p.get('max_transmission', 0):.3f}")
                        
                        if method_code in ['cap', 'both'] and 'cap' in params:
                            with st.expander("🎨 Color Attenuation Prior (CAP) Algorithm - Detailed Analysis", expanded=True):
                                cap_p = params['cap']
                                
                                # Haze Level Visualization
                                st.markdown("#### 📈 Haze Level Detection")
                                st.markdown("""
                                **Explanation:** The CAP algorithm detects haze by analyzing the relationship between 
                                brightness (Value) and saturation in HSV color space. Haze causes brightness to increase 
                                while saturation decreases, creating a predictable pattern.
                                """)
                                haze_level = cap_p.get('haze_level', 0)
                                haze_col1, haze_col2 = st.columns([1, 2])
                                with haze_col1:
                                    st.metric("Detected Haze Level", f"{haze_level:.3f}",
                                            delta=f"{'Light' if haze_level < 0.3 else 'Medium' if haze_level < 0.7 else 'Heavy'} Haze",
                                            delta_color="off")
                                with haze_col2:
                                    fig_gauge = create_haze_level_gauge(haze_level)
                                    chart_counter += 1
                                    st.plotly_chart(fig_gauge, use_container_width=True, key=f"chart_{chart_counter}_haze_gauge_cap_both")
                                
                                st.markdown("---")
                                
                                # Atmospheric Light
                                st.markdown("#### 🌅 Atmospheric Light Estimation")
                                st.markdown("""
                                **Explanation:** Similar to DCP, atmospheric light is estimated from the brightest pixels 
                                in the haziest regions (top 0.1% of depth map). This represents the color of the haze.
                                """)
                                A = cap_p.get('atmospheric_light', [0, 0, 0])
                                atm_col1, atm_col2 = st.columns([1, 2])
                                with atm_col1:
                                    st.write("**RGB Values:**")
                                    st.write(f"🔴 Red: **{A[0]:.3f}**")
                                    st.write(f"🟢 Green: **{A[1]:.3f}**")
                                    st.write(f"🔵 Blue: **{A[2]:.3f}**")
                                with atm_col2:
                                    fig_atm = create_atmospheric_light_chart(A, "Atmospheric Light RGB Components")
                                    chart_counter += 1
                                    st.plotly_chart(fig_atm, use_container_width=True, key=f"chart_{chart_counter}_atm_cap_both")
                                
                                st.markdown("---")
                                
                                # Algorithm Parameters
                                st.markdown("#### ⚙️ Algorithm Parameters")
                                st.markdown("""
                                **Explanation:** CAP uses a linear model to estimate depth from color:
                                - **Beta (β):** Controls transmission decay rate (adaptive based on haze level)
                                - **Filter Radius (r):** Size of guided filter window (8 pixels)
                                - **Epsilon (ε):** Regularization parameter for guided filtering (0.04)
                                - **Theta (θ):** Learned coefficients from training: D = θ₀ + θ₁·V + θ₂·S + ε
                                  where V = brightness, S = saturation
                                """)
                                param_col1, param_col2, param_col3, param_col4 = st.columns(4)
                                with param_col1:
                                    st.metric("Beta (β)", f"{cap_p.get('beta', 0):.3f}")
                                with param_col2:
                                    st.metric("Filter Radius", f"{cap_p.get('r', 0)} px")
                                with param_col3:
                                    st.metric("Epsilon", f"{cap_p.get('eps', 0):.4f}")
                                with param_col4:
                                    st.write("**Theta Values:**")
                                    st.write(f"θ₀: {cap_p.get('theta_0', 0):.4f}")
                                    st.write(f"θ₁: {cap_p.get('theta_1', 0):.4f}")
                                    st.write(f"θ₂: {cap_p.get('theta_2', 0):.4f}")
                                
                                st.markdown("---")
                                
                                # Depth and Transmission Statistics
                                st.markdown("#### 📊 Depth Map & Transmission Statistics")
                                st.markdown("""
                                **Explanation:** 
                                - **Depth Map:** Estimated scene depth based on color attenuation. Higher values = farther objects (more haze)
                                - **Transmission:** Computed as t = exp(-β·D). Lower values = more haze, higher = clearer
                                """)
                                
                                if 'cap' in intermediates and 'depth_map_filtered' in intermediates['cap']:
                                    depth_map = intermediates['cap']['depth_map_filtered']
                                    trans_map = intermediates['cap'].get('transmission', None)
                                    
                                    depth_col1, depth_col2 = st.columns(2)
                                    with depth_col1:
                                        st.write("**Depth Map Statistics:**")
                                        st.metric("Mean Depth", f"{cap_p.get('mean_depth', 0):.3f}")
                                        st.caption("Higher = more distant/hazy regions")
                                        fig_depth = create_depth_histogram(depth_map, "Depth Map Distribution")
                                        chart_counter += 1
                                        st.plotly_chart(fig_depth, use_container_width=True, key=f"chart_{chart_counter}_depth_cap_both")
                                    
                                    with depth_col2:
                                        st.write("**Transmission Statistics:**")
                                        st.metric("Mean", f"{cap_p.get('mean_transmission', 0):.3f}")
                                        st.metric("Min", f"{cap_p.get('min_transmission', 0):.3f}")
                                        st.metric("Max", f"{cap_p.get('max_transmission', 0):.3f}")
                                        if trans_map is not None:
                                            fig_trans = create_transmission_histogram(trans_map, "Transmission Map Distribution")
                                            chart_counter += 1
                                            st.plotly_chart(fig_trans, use_container_width=True, key=f"chart_{chart_counter}_trans_cap_both")
                                else:
                                    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
                                    with stat_col1:
                                        st.metric("Mean Depth", f"{cap_p.get('mean_depth', 0):.3f}")
                                    with stat_col2:
                                        st.metric("Mean Trans", f"{cap_p.get('mean_transmission', 0):.3f}")
                                    with stat_col3:
                                        st.metric("Min Trans", f"{cap_p.get('min_transmission', 0):.3f}")
                                    with stat_col4:
                                        st.metric("Max Trans", f"{cap_p.get('max_transmission', 0):.3f}")
                    
                    # Intermediate Results Section
                    if show_intermediates and intermediates:
                        st.markdown("---")
                        st.markdown("### 🖼️ Intermediate Processing Steps - Algorithm Visualization")
                        st.markdown("""
                        **Purpose:** These visualizations show how the algorithm processes the image step-by-step. 
                        Understanding these intermediate results helps explain how dehazing works.
                        """)
                        
                        if method_code in ['dcp', 'both'] and 'dcp' in intermediates:
                            with st.expander("🔍 Dark Channel Prior (DCP) Processing Pipeline", expanded=False):
                                dcp_i = intermediates['dcp']
                                
                                st.markdown("#### Step 1: Dark Channel Prior Computation")
                                st.markdown("""
                                **What it shows:** For each pixel, we find the minimum RGB value in a 15×15 neighborhood. 
                                In natural images, most patches have very dark pixels (except sky). Hazy regions appear 
                                brighter in the dark channel because haze adds brightness.
                                """)
                                dark_channel = dcp_i.get('dark_channel', None)
                                if dark_channel is not None:
                                    dark_display = (dark_channel * 255).astype(np.uint8)
                                    st.image(dark_display, use_container_width=True, channels="GRAY")
                                    st.caption("Bright regions = more haze, Dark regions = clearer areas")
                                
                                st.markdown("---")
                                
                                st.markdown("#### Step 2: Transmission Map Estimation")
                                st.markdown("""
                                **What it shows:** Initial estimate of transmission using the formula: 
                                t = 1 - ω·dark_channel, where ω controls haze removal strength. 
                                Lower values (darker) = more haze, higher values (brighter) = clearer.
                                """)
                                te = dcp_i.get('transmission_estimate', None)
                                if te is not None:
                                    te_display = (te * 255).astype(np.uint8)
                                    st.image(te_display, use_container_width=True, channels="GRAY")
                                    st.caption("Initial transmission estimate - may have artifacts")
                                
                                st.markdown("---")
                                
                                st.markdown("#### Step 3: Transmission Map Refinement")
                                st.markdown("""
                                **What it shows:** Guided filtering smooths the transmission map while preserving edges. 
                                This removes artifacts and creates a more natural-looking result. The guided filter uses 
                                the original grayscale image as guidance.
                                """)
                                tr = dcp_i.get('transmission_refined', None)
                                if tr is not None:
                                    tr_display = (tr * 255).astype(np.uint8)
                                    st.image(tr_display, use_container_width=True, channels="GRAY")
                                    st.caption("Refined transmission map - smoother and more accurate")
                        
                        if method_code in ['cap', 'both'] and 'cap' in intermediates:
                            with st.expander("🔍 Color Attenuation Prior (CAP) Processing Pipeline", expanded=False):
                                cap_i = intermediates['cap']
                                
                                st.markdown("#### Step 1: Depth Map Estimation")
                                st.markdown("""
                                **What it shows:** Depth is estimated using a linear model: D = θ₀ + θ₁·V + θ₂·S + ε
                                where V = brightness (Value channel) and S = saturation. Haze causes objects to appear 
                                brighter but less saturated as distance increases. Higher values = farther/more hazy.
                                """)
                                depth = cap_i.get('depth_map', None)
                                if depth is not None:
                                    depth_norm = (depth - np.min(depth)) / (np.max(depth) - np.min(depth) + 1e-8)
                                    depth_display = (depth_norm * 255).astype(np.uint8)
                                    st.image(depth_display, use_container_width=True, channels="GRAY")
                                    st.caption("Brighter regions = farther objects (more haze)")
                                
                                st.markdown("---")
                                
                                st.markdown("#### Step 2: Depth Map Filtering")
                                st.markdown("""
                                **What it shows:** Local minima filtering finds the minimum depth in each neighborhood, 
                                then guided filtering smooths the result while preserving edges. This creates a more 
                                accurate and smooth depth map.
                                """)
                                depth_filt = cap_i.get('depth_map_filtered', None)
                                if depth_filt is not None:
                                    depth_filt_norm = (depth_filt - np.min(depth_filt)) / (np.max(depth_filt) - np.min(depth_filt) + 1e-8)
                                    depth_filt_display = (depth_filt_norm * 255).astype(np.uint8)
                                    st.image(depth_filt_display, use_container_width=True, channels="GRAY")
                                    st.caption("Filtered depth map - smoother and more accurate")
                                
                                st.markdown("---")
                                
                                st.markdown("#### Step 3: Transmission Map Computation")
                                st.markdown("""
                                **What it shows:** Transmission is computed from depth using: t = exp(-β·D)
                                where β controls the decay rate. This converts depth information into transmission values 
                                that can be used for image recovery. Lower values = more haze.
                                """)
                                trans = cap_i.get('transmission', None)
                                if trans is not None:
                                    trans_display = (trans * 255).astype(np.uint8)
                                    st.image(trans_display, use_container_width=True, channels="GRAY")
                                    st.caption("Transmission map - darker regions need more dehazing")
                    
                    # Summary Section
                    if show_parameters:
                        st.markdown("---")
                        st.subheader("📋 Processing Summary")
                        st.markdown("""
                        **Summary:** This section provides a quick overview of all key processing parameters and results.
                        """)
                        
                        summary_col1, summary_col2, summary_col3 = st.columns(3)
                        
                        with summary_col1:
                            st.markdown("**⚙️ Processing Info**")
                            if 'processing_info' in locals():
                                st.write(f"• Method: {processing_info['method'].upper()}")
                                st.write(f"• Image Size: {processing_info['image_size']}")
                                st.write(f"• Processing Time: {processing_info['elapsed_time']:.2f}s")
                        
                        with summary_col2:
                            st.markdown("**🌫️ Haze Detection**")
                            if method_code in ['dcp', 'both'] and 'dcp' in params:
                                dcp_haze = params['dcp'].get('haze_level', 0)
                                st.write(f"• DCP Haze Level: {dcp_haze:.3f}")
                            if method_code in ['cap', 'both'] and 'cap' in params:
                                cap_haze = params['cap'].get('haze_level', 0)
                                st.write(f"• CAP Haze Level: {cap_haze:.3f}")
                        
                        with summary_col3:
                            st.markdown("**📊 Key Statistics**")
                            if method_code in ['dcp', 'both'] and 'dcp' in params:
                                dcp_mean_t = params['dcp'].get('mean_transmission', 0)
                                st.write(f"• DCP Mean Transmission: {dcp_mean_t:.3f}")
                            if method_code in ['cap', 'both'] and 'cap' in params:
                                cap_mean_t = params['cap'].get('mean_transmission', 0)
                                st.write(f"• CAP Mean Transmission: {cap_mean_t:.3f}")
                
                elif method_code == "dcp":
                    st.subheader("✨ Dehazed Result (Dark Channel Prior)")
                    result_img = results['dcp']

                    _save_dataset_pair(
                        original_rgb=img_array,
                        dehazed_img=result_img,
                        uploaded_name=uploaded_file.name,
                        method_label=method_code,
                    )

                    st.image(result_img, use_container_width=True, channels="RGB")

                    # Object detection on DCP dehazed result
                    run_det_dcp = st.checkbox(
                        "🔍 Run object detection on dehazed image",
                        value=False,
                        key="det_dcp",
                    )
                    if run_det_dcp:
                        if not _YOLO_AVAILABLE:
                            st.warning(
                                "YOLO / `ultralytics` is not installed. "
                                "Install it with: python -m pip install --user ultralytics"
                            )
                        else:
                            target = st.radio(
                                "Detection source",
                                ["Dehazed image", "Original hazy image"],
                                index=0,
                                horizontal=True,
                                key="det_src_dcp",
                            )
                            det_img_src = (
                                result_img if target == "Dehazed image" else img_array
                            )
                            if det_img_src.dtype != np.uint8:
                                det_img_uint8 = (
                                    np.clip(det_img_src, 0.0, 1.0) * 255
                                ).astype(np.uint8)
                            else:
                                det_img_uint8 = det_img_src

                            conf = st.slider(
                                "Detection confidence",
                                0.05,
                                0.8,
                                0.20,
                                0.05,
                                key="det_conf_dcp",
                            )
                            iou = st.slider(
                                "IoU threshold",
                                0.1,
                                0.9,
                                0.45,
                                0.05,
                                key="det_iou_dcp",
                            )

                            annotated, stats = run_object_detection(
                                det_img_uint8, conf=conf, iou=iou
                            )
                            if annotated is None:
                                st.error(
                                    "Detection failed or model could not be loaded."
                                )
                            else:
                                st.image(
                                    annotated,
                                    use_container_width=True,
                                    channels="RGB",
                                    caption="Detected objects",
                                )
                            if stats:
                                st.write("**Detected objects (class : count):**")
                                st.write(stats)
                            else:
                                st.info(
                                    "No objects detected with the current thresholds."
                                )
                    
                    if download_result:
                        result_uint8 = (result_img * 255).astype(np.uint8)
                        result_pil = Image.fromarray(result_uint8)
                        buf = io.BytesIO()
                        result_pil.save(buf, format='PNG')
                        buf.seek(0)
                        st.download_button(
                            label="📥 Download Dehazed Image",
                            data=buf,
                            file_name="dehazed_image.png",
                            mime="image/png"
                        )
                    
                    if show_comparison:
                        st.markdown("---")
                        st.subheader("📊 Visual Comparison")
                        comparison_col1, comparison_col2 = st.columns(2)
                        with comparison_col1:
                            st.caption("**Original (Hazy) Image**")
                            st.image(img_array, use_container_width=True, channels="RGB")
                        with comparison_col2:
                            st.caption("**Dehazed Result**")
                            st.image(result_img, use_container_width=True, channels="RGB")
                        
                        # Quantitative Comparison Metrics
                        st.markdown("---")
                        st.subheader("📈 Quantitative Analysis - Before vs After")
                        st.markdown("""
                        **Explanation:** These metrics quantify the improvement in image quality after dehazing.
                        """)
                        fig_metrics = create_comparison_metrics(img_array, result_img)
                        chart_counter += 1
                        st.plotly_chart(fig_metrics, use_container_width=True, key=f"chart_{chart_counter}_comparison_dcp_only")
                        
                        # Additional Statistics
                        orig_gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
                        dehz_gray = cv2.cvtColor((result_img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
                        
                        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
                        with metric_col1:
                            improvement = ((np.std(dehz_gray) - np.std(orig_gray)) / np.std(orig_gray)) * 100
                            st.metric("Contrast Improvement", f"{improvement:+.1f}%")
                        with metric_col2:
                            brightness_change = ((np.mean(dehz_gray) - np.mean(orig_gray)) / np.mean(orig_gray)) * 100
                            st.metric("Brightness Change", f"{brightness_change:+.1f}%")
                        with metric_col3:
                            st.metric("Original Contrast", f"{np.std(orig_gray):.1f}")
                        with metric_col4:
                            st.metric("Dehazed Contrast", f"{np.std(dehz_gray):.1f}")
                    
                    # Display Parameters and Intermediates for DCP
                    if show_parameters or show_intermediates:
                        st.markdown("---")
                        st.subheader("🔬 Processing Details")
                        
                        if 'processing_info' in locals():
                            info_col1, info_col2, info_col3 = st.columns(3)
                            with info_col1:
                                st.metric("Processing Time", f"{elapsed:.2f}s")
                            with info_col2:
                                st.metric("Image Size", processing_info['image_size'])
                            with info_col3:
                                st.metric("Method", "DCP")
                        
                        if show_parameters and params and 'dcp' in params:
                            st.markdown("### 📊 Processing Parameters")
                            with st.expander("🌫️ Dark Channel Prior Parameters", expanded=True):
                                dcp_p = params['dcp']
                                param_col1, param_col2 = st.columns(2)
                                
                                with param_col1:
                                    st.write("**Haze Detection:**")
                                    haze_level = dcp_p.get('haze_level', 0)
                                    st.progress(haze_level)
                                    st.caption(f"Haze Level: {haze_level:.3f}")
                                    
                                    st.write("**Atmospheric Light (RGB):**")
                                    A = dcp_p.get('atmospheric_light', [0, 0, 0])
                                    st.write(f"R: {A[0]:.3f} | G: {A[1]:.3f} | B: {A[2]:.3f}")
                                
                                with param_col2:
                                    st.write("**Algorithm Parameters:**")
                                    st.write(f"• Omega (ω): {dcp_p.get('omega', 0):.3f}")
                                    st.write(f"• Transmission Min: {dcp_p.get('t_min', 0):.3f}")
                                    st.write(f"• Patch Size: {dcp_p.get('patch_size', 0)}×{dcp_p.get('patch_size', 0)}")
                                
                                st.write("**Transmission Statistics:**")
                                trans_col1, trans_col2, trans_col3 = st.columns(3)
                                with trans_col1:
                                    st.metric("Mean", f"{dcp_p.get('mean_transmission', 0):.3f}")
                                with trans_col2:
                                    st.metric("Min", f"{dcp_p.get('min_transmission', 0):.3f}")
                                with trans_col3:
                                    st.metric("Max", f"{dcp_p.get('max_transmission', 0):.3f}")
                        
                        if show_intermediates and intermediates and 'dcp' in intermediates:
                            st.markdown("### 🖼️ Intermediate Processing Steps")
                            with st.expander("🔍 Dark Channel Prior Intermediates", expanded=False):
                                dcp_i = intermediates['dcp']
                                
                                st.write("**1. Dark Channel Prior**")
                                dark_channel = dcp_i.get('dark_channel', None)
                                if dark_channel is not None:
                                    dark_display = (dark_channel * 255).astype(np.uint8)
                                    st.image(dark_display, use_container_width=True, channels="GRAY")
                                
                                st.write("**2. Transmission Map (Estimated)**")
                                te = dcp_i.get('transmission_estimate', None)
                                if te is not None:
                                    te_display = (te * 255).astype(np.uint8)
                                    st.image(te_display, use_container_width=True, channels="GRAY")
                                
                                st.write("**3. Transmission Map (Refined)**")
                                tr = dcp_i.get('transmission_refined', None)
                                if tr is not None:
                                    tr_display = (tr * 255).astype(np.uint8)
                                    st.image(tr_display, use_container_width=True, channels="GRAY")
                
                else:  # cap
                    st.subheader("✨ Dehazed Result (Color Attenuation Prior)")
                    result_img = results['cap']

                    _save_dataset_pair(
                        original_rgb=img_array,
                        dehazed_img=result_img,
                        uploaded_name=uploaded_file.name,
                        method_label=method_code,
                    )

                    st.image(result_img, use_container_width=True, channels="RGB")

                    # Object detection on CAP dehazed result
                    run_det_cap = st.checkbox(
                        "🔍 Run object detection on dehazed image",
                        value=False,
                        key="det_cap",
                    )
                    if run_det_cap:
                        if not _YOLO_AVAILABLE:
                            st.warning(
                                "YOLO / `ultralytics` is not installed. "
                                "Install it with: python -m pip install --user ultralytics"
                            )
                        else:
                            target = st.radio(
                                "Detection source",
                                ["Dehazed image", "Original hazy image"],
                                index=0,
                                horizontal=True,
                                key="det_src_cap",
                            )
                            det_img_src = (
                                result_img if target == "Dehazed image" else img_array
                            )
                            if det_img_src.dtype != np.uint8:
                                det_img_uint8 = (
                                    np.clip(det_img_src, 0.0, 1.0) * 255
                                ).astype(np.uint8)
                            else:
                                det_img_uint8 = det_img_src

                            conf = st.slider(
                                "Detection confidence",
                                0.05,
                                0.8,
                                0.20,
                                0.05,
                                key="det_conf_cap",
                            )
                            iou = st.slider(
                                "IoU threshold",
                                0.1,
                                0.9,
                                0.45,
                                0.05,
                                key="det_iou_cap",
                            )

                            annotated, stats = run_object_detection(
                                det_img_uint8, conf=conf, iou=iou
                            )
                            if annotated is None:
                                st.error(
                                    "Detection failed or model could not be loaded."
                                )
                            else:
                                st.image(
                                    annotated,
                                    use_container_width=True,
                                    channels="RGB",
                                    caption="Detected objects",
                                )
                            if stats:
                                st.write("**Detected objects (class : count):**")
                                st.write(stats)
                            else:
                                st.info(
                                    "No objects detected with the current thresholds."
                                )
                    
                    if download_result:
                        result_uint8 = (result_img * 255).astype(np.uint8)
                        result_pil = Image.fromarray(result_uint8)
                        buf = io.BytesIO()
                        result_pil.save(buf, format='PNG')
                        buf.seek(0)
                        st.download_button(
                            label="📥 Download Dehazed Image",
                            data=buf,
                            file_name="dehazed_image.png",
                            mime="image/png"
                        )
                    
                    if show_comparison:
                        st.markdown("---")
                        st.subheader("📊 Visual Comparison")
                        comparison_col1, comparison_col2 = st.columns(2)
                        with comparison_col1:
                            st.caption("**Original (Hazy) Image**")
                            st.image(img_array, use_container_width=True, channels="RGB")
                        with comparison_col2:
                            st.caption("**Dehazed Result**")
                            st.image(result_img, use_container_width=True, channels="RGB")
                        
                        # Quantitative Comparison Metrics
                        st.markdown("---")
                        st.subheader("📈 Quantitative Analysis - Before vs After")
                        st.markdown("""
                        **Explanation:** These metrics quantify the improvement in image quality after dehazing.
                        """)
                        fig_metrics = create_comparison_metrics(img_array, result_img)
                        chart_counter += 1
                        st.plotly_chart(fig_metrics, use_container_width=True, key=f"chart_{chart_counter}_comparison_cap_only")
                        
                        # Additional Statistics
                        orig_gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
                        dehz_gray = cv2.cvtColor((result_img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
                        
                        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
                        with metric_col1:
                            improvement = ((np.std(dehz_gray) - np.std(orig_gray)) / np.std(orig_gray)) * 100
                            st.metric("Contrast Improvement", f"{improvement:+.1f}%")
                        with metric_col2:
                            brightness_change = ((np.mean(dehz_gray) - np.mean(orig_gray)) / np.mean(orig_gray)) * 100
                            st.metric("Brightness Change", f"{brightness_change:+.1f}%")
                        with metric_col3:
                            st.metric("Original Contrast", f"{np.std(orig_gray):.1f}")
                        with metric_col4:
                            st.metric("Dehazed Contrast", f"{np.std(dehz_gray):.1f}")
                    
                    # Display Parameters and Intermediates for CAP
                    if show_parameters or show_intermediates:
                        st.markdown("---")
                        st.subheader("🔬 Processing Details")
                        
                        if 'processing_info' in locals():
                            info_col1, info_col2, info_col3 = st.columns(3)
                            with info_col1:
                                st.metric("Processing Time", f"{elapsed:.2f}s")
                            with info_col2:
                                st.metric("Image Size", processing_info['image_size'])
                            with info_col3:
                                st.metric("Method", "CAP")
                        
                        if show_parameters and params and 'cap' in params:
                            st.markdown("### 📊 Processing Parameters")
                            with st.expander("🎨 Color Attenuation Prior Parameters", expanded=True):
                                cap_p = params['cap']
                                param_col1, param_col2 = st.columns(2)
                                
                                with param_col1:
                                    st.write("**Haze Detection:**")
                                    haze_level = cap_p.get('haze_level', 0)
                                    st.progress(haze_level)
                                    st.caption(f"Haze Level: {haze_level:.3f}")
                                    
                                    st.write("**Atmospheric Light (RGB):**")
                                    A = cap_p.get('atmospheric_light', [0, 0, 0])
                                    st.write(f"R: {A[0]:.3f} | G: {A[1]:.3f} | B: {A[2]:.3f}")
                                
                                with param_col2:
                                    st.write("**Algorithm Parameters:**")
                                    st.write(f"• Beta (β): {cap_p.get('beta', 0):.3f}")
                                    st.write(f"• Filter Radius: {cap_p.get('r', 0)}")
                                    st.write(f"• Epsilon: {cap_p.get('eps', 0):.4f}")
                                    st.write(f"• Theta: [{cap_p.get('theta_0', 0):.3f}, {cap_p.get('theta_1', 0):.3f}, {cap_p.get('theta_2', 0):.3f}]")
                                
                                st.write("**Depth & Transmission Statistics:**")
                                stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
                                with stat_col1:
                                    st.metric("Mean Depth", f"{cap_p.get('mean_depth', 0):.3f}")
                                with stat_col2:
                                    st.metric("Mean Trans", f"{cap_p.get('mean_transmission', 0):.3f}")
                                with stat_col3:
                                    st.metric("Min Trans", f"{cap_p.get('min_transmission', 0):.3f}")
                                with stat_col4:
                                    st.metric("Max Trans", f"{cap_p.get('max_transmission', 0):.3f}")
                        
                        if show_intermediates and intermediates and 'cap' in intermediates:
                            st.markdown("### 🖼️ Intermediate Processing Steps")
                            with st.expander("🔍 Color Attenuation Prior Intermediates", expanded=False):
                                cap_i = intermediates['cap']
                                
                                st.write("**1. Depth Map**")
                                depth = cap_i.get('depth_map', None)
                                if depth is not None:
                                    depth_norm = (depth - np.min(depth)) / (np.max(depth) - np.min(depth) + 1e-8)
                                    depth_display = (depth_norm * 255).astype(np.uint8)
                                    st.image(depth_display, use_container_width=True, channels="GRAY")
                                
                                st.write("**2. Filtered Depth Map**")
                                depth_filt = cap_i.get('depth_map_filtered', None)
                                if depth_filt is not None:
                                    depth_filt_norm = (depth_filt - np.min(depth_filt)) / (np.max(depth_filt) - np.min(depth_filt) + 1e-8)
                                    depth_filt_display = (depth_filt_norm * 255).astype(np.uint8)
                                    st.image(depth_filt_display, use_container_width=True, channels="GRAY")
                                
                                st.write("**3. Transmission Map**")
                                trans = cap_i.get('transmission', None)
                                if trans is not None:
                                    trans_display = (trans * 255).astype(np.uint8)
                                    st.image(trans_display, use_container_width=True, channels="GRAY")
        
        st.success("✅ Processing complete!")
else:
    # Show instructions when no image is uploaded
    st.info("👆 Upload a hazy image above to start the dehazing and analysis workflow.")

# ============================
# Dataset Results & Evaluation
# ============================

st.markdown("---")
st.markdown("<div class='section-header'>Step 3 – Processed dataset gallery</div>", unsafe_allow_html=True)
st.markdown(
    "<p class='section-subtitle'>Every time you dehaze an image above, the original hazy input and "
    "its dehazed result are saved into the dataset folders below. This gallery lets you review "
    "previous runs as a small dataset.</p>",
    unsafe_allow_html=True,
)
st.markdown("### 📂 Dataset Results Gallery")

paths = _ensure_project_folders()
base_dir = Path(__file__).parent
dataset_root = paths["dataset_root"]
hazy_dir = paths["dataset_hazy"]
dehazed_dir = paths["dataset_dehazed"]
detection_dir = paths["results_detection"]

dataset_pairs = []
if hazy_dir.exists() and dehazed_dir.exists():
    for hazy_path in sorted(hazy_dir.iterdir()):
        if not hazy_path.is_file() or hazy_path.suffix.lower() not in IMAGE_EXTS:
            continue
        dehazed_path = dehazed_dir / hazy_path.name
        if not dehazed_path.is_file():
            continue
        dataset_pairs.append((hazy_path, dehazed_path))

if not dataset_pairs:
    st.info(
        "No processed dataset pairs found yet.\n\n"
        "Run the dehazing above; each time you process an image, the original and "
        "dehazed result are saved into `dataset/hazy` and `dataset/dehazed`."
    )
else:
    # Small dataset summary
    total_hazy = len([p for p in hazy_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    total_dehazed = len([p for p in dehazed_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    total_pairs = len(dataset_pairs)

    # Average metrics & processing time from latest evaluation CSV if present
    avg_contrast_before = None
    avg_contrast_after = None
    avg_time = None
    eval_csv = paths["evaluation"] / "dataset_metrics.csv"
    if eval_csv.exists():
        try:
            rows = []
            with open(eval_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    rows.append(r)
            if rows:
                def _safe_float(x):
                    try:
                        return float(x)
                    except Exception:
                        return None
                cb = [v for v in (_safe_float(r.get("contrast_before")) for r in rows) if v is not None]
                ca = [v for v in (_safe_float(r.get("contrast_after")) for r in rows) if v is not None]
                tt = [v for v in (_safe_float(r.get("processing_time_sec")) for r in rows) if v is not None]
                if cb:
                    avg_contrast_before = float(np.mean(cb))
                if ca:
                    avg_contrast_after = float(np.mean(ca))
                if tt:
                    avg_time = float(np.mean(tt))
        except Exception:
            pass

    s1, s2, s3, s4, s5 = st.columns(5)
    with s1:
        st.metric("Total hazy", total_hazy)
    with s2:
        st.metric("Total dehazed", total_dehazed)
    with s3:
        st.metric("Matched pairs", total_pairs)
    with s4:
        if avg_contrast_before is not None and avg_contrast_after is not None:
            st.metric("Avg contrast", f"{avg_contrast_before:.2f} → {avg_contrast_after:.2f}")
        else:
            st.metric("Avg contrast", "—")
    with s5:
        st.metric("Avg time (s)", f"{avg_time:.2f}" if avg_time is not None else "—")

    max_pairs = st.slider(
        "Number of dataset pairs to display",
        1,
        min(12, len(dataset_pairs)),
        min(6, len(dataset_pairs)),
        key="dataset_gallery_pairs",
    )

    for hazy_path, dehazed_path in dataset_pairs[:max_pairs]:
        with st.container():
            st.markdown("<div class='dataset-card'>", unsafe_allow_html=True)
            card_cols = st.columns(3)
            with card_cols[0]:
                st.markdown(f"**{hazy_path.name}**")
                hazy_img = cv2.imread(str(hazy_path))
                if hazy_img is not None:
                    hazy_rgb = cv2.cvtColor(hazy_img, cv2.COLOR_BGR2RGB)
                    st.image(hazy_rgb, use_container_width=True, caption="Hazy")
            with card_cols[1]:
                dehazed_img = cv2.imread(str(dehazed_path))
                if dehazed_img is not None:
                    dehazed_rgb = cv2.cvtColor(dehazed_img, cv2.COLOR_BGR2RGB)
                    st.image(dehazed_rgb, use_container_width=True, caption="Dehazed")
            with card_cols[2]:
                det_path = detection_dir / hazy_path.name
                if det_path.is_file():
                    det_img = cv2.imread(str(det_path))
                    if det_img is not None:
                        det_rgb = cv2.cvtColor(det_img, cv2.COLOR_BGR2RGB)
                        st.image(det_rgb, use_container_width=True, caption="Detection")
                else:
                    st.caption("Detection")
                    st.info("No detection result saved for this image.")
            st.markdown("</div>", unsafe_allow_html=True)

# ============================
# Dataset Evaluation Statistics
# ============================

st.markdown("---")
st.markdown("<div class='section-header'>Step 4 – Export dataset statistics</div>", unsafe_allow_html=True)
st.markdown(
    "<p class='section-subtitle'>For each matched hazy/dehazed pair above, the app computes basic "
    "image statistics (brightness, contrast and edge strength) and lets you export them as a CSV "
    "file for offline analysis in Excel, Sheets or other tools.</p>",
    unsafe_allow_html=True,
)
st.markdown("### 📊 Dataset Evaluation (Before vs After Statistics)")

if not dataset_pairs:
    st.info("Dataset evaluation will appear here once you have at least one matched hazy/dehazed pair.")
else:
    records = []
    for hazy_path, dehazed_path in dataset_pairs:
        hazy_img = cv2.imread(str(hazy_path))
        dehazed_img = cv2.imread(str(dehazed_path))
        if hazy_img is None or dehazed_img is None:
            continue

        h, w = hazy_img.shape[:2]
        hazy_gray = cv2.cvtColor(hazy_img, cv2.COLOR_BGR2GRAY)
        dehazed_gray = cv2.cvtColor(dehazed_img, cv2.COLOR_BGR2GRAY)

        b_before, c_before, e_before = _compute_gray_metrics(hazy_gray)
        b_after, c_after, e_after = _compute_gray_metrics(dehazed_gray)

        record = {
            "image_name": hazy_path.name,
            "width": int(w),
            "height": int(h),
            "brightness_before": b_before,
            "brightness_after": b_after,
            "contrast_before": c_before,
            "contrast_after": c_after,
            "edge_strength_before": e_before,
            "edge_strength_after": e_after,
            "contrast_improvement": c_after - c_before,
            "brightness_change": b_after - b_before,
            "edge_improvement": e_after - e_before,
        }
        records.append(record)

    if not records:
        st.info("No valid images were found for evaluation.")
    else:
        # Minimal UI: only provide CSV download, no extra stats or charts.
        st.markdown("#### 📥 Export Dataset Evaluation (CSV)")

        csv_buffer = io.StringIO()
        csv_writer = csv.DictWriter(csv_buffer, fieldnames=list(records[0].keys()))
        csv_writer.writeheader()
        csv_writer.writerows(records)
        csv_data = csv_buffer.getvalue()
        st.download_button(
            "Download CSV",
            data=csv_data,
            file_name="dataset_evaluation.csv",
            mime="text/csv",
        )

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666; padding: 1rem;'>"
    "Image Dehazing Tool | Powered by Dark Channel Prior & Color Attenuation Prior"
    "</div>",
    unsafe_allow_html=True
)
