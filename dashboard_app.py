from typing import Dict, Tuple, Optional
from pathlib import Path
from collections import Counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from scipy import signal as sig

# Optional: YOLO object detection via ultralytics
try:
    from ultralytics import YOLO

    _YOLO_AVAILABLE = True
except Exception:
    YOLO = None  # type: ignore
    _YOLO_AVAILABLE = False


st.set_page_config(
    page_title="Hazing & Dehazing + Object Detection Dashboard",
    layout="wide",
)


# ============================
# Dataset helper utilities
# ============================

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _list_images(folder: Path) -> list[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    return [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]


def inject_custom_css() -> None:
    """Light styling to make the UI look more polished."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        .dehaze-card {
            padding: 1rem 1.25rem;
            border-radius: 0.75rem;
            background: rgba(15, 23, 42, 0.03);
            border: 1px solid rgba(148, 163, 184, 0.35);
        }
        .metric-card {
            padding: 0.75rem 0.9rem;
            border-radius: 0.6rem;
            background: rgba(15, 23, 42, 0.02);
            border: 1px solid rgba(148, 163, 184, 0.25);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================
# Color Attenuation Dehazing
# ============================

def guide(I: np.ndarray, P: np.ndarray, r: int, e: float) -> np.ndarray:
    """Guided filter used in the color-attenuation method."""
    h, w = np.shape(I)
    window = np.ones((r, r)) / (r * r)

    meanI = sig.convolve2d(I, window, mode="same")
    meanP = sig.convolve2d(P, window, mode="same")

    corrI = sig.convolve2d(I * I, window, mode="same")
    corrIP = sig.convolve2d(I * P, window, mode="same")

    varI = corrI - meanI * meanI
    covIP = corrIP - meanI * meanP
    a = covIP / (varI + e)
    b = meanP - a * meanI

    meana = sig.convolve2d(a, window, mode="same")
    meanb = sig.convolve2d(b, window, mode="same")

    q = meana * I + meanb
    return q


def localmin(D: np.ndarray, r: int = 15) -> np.ndarray:
    """Local minimum used as a coarse depth prior."""
    R = int(r / 2)
    imax = D.shape[0]
    jmax = D.shape[1]
    LM = np.zeros([imax, jmax])
    for i in np.arange(D.shape[0]):
        for j in np.arange(D.shape[1]):
            iL = np.max([i - R, 0])
            iR = np.min([i + R, imax])
            jT = np.max([j - R, 0])
            jB = np.min([j + R, jmax])
            LM[i, j] = np.min(D[iL : iR + 1, jT : jB + 1])
    return LM


def postprocessing_with_v(
    GD: np.ndarray, I_rgb01: np.ndarray, V01: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Post-processing from the original script, parameterized by V.

    Returns:
        J_rgb01: dehazed RGB image in [0,1]
        transmission: estimated transmission map in [0.1, 0.9]
    """
    # indices of the columnised image GD
    flat_indices = np.argsort(GD, axis=None)
    R, C = GD.shape
    top_indices_flat = flat_indices[int(np.round(0.999 * R * C)) : :]
    top_indices = np.unravel_index(top_indices_flat, GD.shape)

    max_v_index = np.unravel_index(np.argmax(V01[top_indices], axis=None), V01.shape)
    A = I_rgb01[max_v_index[0], max_v_index[1], :]

    beta = 1.0
    transmission = np.minimum(np.maximum(np.exp(-1 * beta * GD), 0.1), 0.9)
    transmission3 = np.repeat(transmission[:, :, None], 3, axis=2)

    J = A + (I_rgb01 - A) / transmission3
    J = J - np.min(J)
    J = J / (np.max(J) + 1e-8)
    return J, transmission


def dehaze_color_attenuation(
    bgr_image: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply the Color Attenuation Prior dehazing method.

    Returns:
        dehazed_rgb: dehazed image (RGB, uint8)
        depth_map: estimated depth map (float64)
        guided_depth: guided/filtered depth map (float64)
        transmission: transmission map (float64)
    """
    # Convert BGR to RGB & HSV like in original script
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    H, S, V = cv2.split(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV))
    V01 = V / 255.0
    S01 = S / 255.0

    # Depth map from Zhu et al.
    theta_0 = 0.121779
    theta_1 = 0.959710
    theta_2 = -0.780245
    sigma = 0.041337
    epsilon = np.random.normal(0, sigma, H.shape)
    D = theta_0 + theta_1 * V01 + theta_2 * S01 + epsilon

    # Local minima & guided filtering
    LMD = localmin(D, 15)
    r = 8
    eps = 0.2 * 0.2
    GD = guide(D, LMD, r, eps)

    # Final dehazing
    rgb01 = rgb_image.astype(np.float64) / 255.0
    J01, transmission = postprocessing_with_v(GD, rgb01, V01)

    dehazed_rgb = (np.clip(J01, 0.0, 1.0) * 255).astype(np.uint8)
    return dehazed_rgb, D, GD, transmission


# ============================
# Dark Channel Prior Dehazing
# ============================

def dark_channel(im: np.ndarray, sz: int) -> np.ndarray:
    b, g, r = cv2.split(im)
    dc = cv2.min(cv2.min(r, g), b)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (sz, sz))
    dark = cv2.erode(dc, kernel)
    return dark


def atm_light(im: np.ndarray, dark: np.ndarray) -> np.ndarray:
    h, w = im.shape[:2]
    imsz = h * w
    numpx = int(max(np.floor(imsz / 1000), 1))

    darkvec = dark.reshape(imsz, 1)
    imvec = im.reshape(imsz, 3)

    indices = darkvec.argsort()
    indices = indices[imsz - numpx : :]

    atmsum = np.zeros([1, 3])
    for ind in range(1, numpx):
        atmsum = atmsum + imvec[indices[ind]]

    A = atmsum / numpx
    return A


def transmission_estimate(im: np.ndarray, A: np.ndarray, sz: int) -> np.ndarray:
    omega = 0.95
    im3 = np.empty(im.shape, im.dtype)

    for ind in range(0, 3):
        im3[:, :, ind] = im[:, :, ind] / A[0, ind]

    transmission = 1 - omega * dark_channel(im3, sz)
    return transmission


def guided_filter(im: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    mean_I = cv2.boxFilter(im, cv2.CV_64F, (r, r))
    mean_p = cv2.boxFilter(p, cv2.CV_64F, (r, r))
    mean_Ip = cv2.boxFilter(im * p, cv2.CV_64F, (r, r))
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(im * im, cv2.CV_64F, (r, r))
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_64F, (r, r))
    mean_b = cv2.boxFilter(b, cv2.CV_64F, (r, r))

    q = mean_a * im + mean_b
    return q


def transmission_refine(im: np.ndarray, et: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    gray = np.float64(gray) / 255
    r = 60
    eps = 0.0001
    t = guided_filter(gray, et, r, eps)
    return t


def recover(im: np.ndarray, t: np.ndarray, A: np.ndarray, tx: float = 0.1) -> np.ndarray:
    res = np.empty(im.shape, im.dtype)
    t = cv2.max(t, tx)

    for ind in range(0, 3):
        res[:, :, ind] = (im[:, :, ind] - A[0, ind]) / t + A[0, ind]

    return res


def dehaze_dark_channel(
    bgr_image: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the Dark Channel Prior dehazing method.

    Returns:
        dehazed_rgb: dehazed image (RGB, uint8)
        dark: dark channel map
        transmission: refined transmission map
    """
    src = bgr_image.copy()
    I = src.astype("float64") / 255

    dark = dark_channel(I, 15)
    A = atm_light(I, dark)
    te = transmission_estimate(I, A, 15)
    t = transmission_refine(src, te)
    J = recover(I, t, A, 0.1)

    dehazed_bgr = np.clip(J * 255, 0, 255).astype(np.uint8)
    dehazed_rgb = cv2.cvtColor(dehazed_bgr, cv2.COLOR_BGR2RGB)
    return dehazed_rgb, dark, t


# ============================
# Object Detection (YOLO)
# ============================


@st.cache_resource(show_spinner=False)
def load_yolo_model() -> Optional["YOLO"]:
    if not _YOLO_AVAILABLE:
        return None
    try:
        # Uses the default lightweight YOLOv8n model
        return YOLO("yolov8n.pt")  # type: ignore[arg-type]
    except Exception:
        return None


def run_object_detection(
    rgb_image: np.ndarray, conf: float, iou: float
) -> Tuple[Optional[np.ndarray], Dict[str, int]]:
    """Run YOLO object detection on an RGB image."""
    if not _YOLO_AVAILABLE:
        return None, {}

    model = load_yolo_model()
    if model is None:
        return None, {}

    results = model(rgb_image, verbose=False, conf=conf, iou=iou)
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
                cls_name = (
                    names[cls_int] if 0 <= cls_int < len(names) else str(cls_int)
                )
            else:
                cls_name = str(cls_int)
            stats[cls_name] = stats.get(cls_name, 0) + 1

    return annotated_rgb, stats


# ============================
# Utility helpers
# ============================


def contrast_std(gray: np.ndarray) -> float:
    return float(np.std(gray))


def to_gray01(rgb_image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    return gray.astype(np.float32) / 255.0


def plot_histograms(before_rgb: np.ndarray, after_rgb: np.ndarray) -> plt.Figure:
    before_gray = to_gray01(before_rgb)
    after_gray = to_gray01(after_rgb)

    fig, ax = plt.subplots(1, 2, figsize=(8, 3))

    ax[0].hist(before_gray.ravel(), bins=50, color="gray", alpha=0.8)
    ax[0].set_title("Intensity Histogram (Before)")
    ax[0].set_xlim(0, 1)

    ax[1].hist(after_gray.ravel(), bins=50, color="tab:blue", alpha=0.8)
    ax[1].set_title("Intensity Histogram (After)")
    ax[1].set_xlim(0, 1)

    fig.tight_layout()
    return fig


def plot_depth_like_map(depth: np.ndarray, title: str) -> plt.Figure:
    fig, ax = plt.subplots(1, 1, figsize=(4, 3))
    im = ax.imshow(depth, cmap="magma")
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


# ============================
# Streamlit UI
# ============================


def main() -> None:
    inject_custom_css()

    st.markdown(
        "<h2 style='text-align:center;margin-bottom:0.2rem;'>Image Hazing / Dehazing Dashboard</h2>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align:center;color:#64748b;margin-bottom:1.2rem;'>Upload a hazy image, compare dehazing algorithms, view depth/transmission maps and run object detection.</p>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Controls")
        uploaded = st.file_uploader(
            "Upload an image", type=["png", "jpg", "jpeg", "bmp", "tiff"]
        )
        algo = st.selectbox(
            "Dehazing algorithm",
            ("Color Attenuation Prior", "Dark Channel Prior"),
        )

        st.markdown("---")
        detect = st.checkbox("Run object detection", value=True)
        detect_target = st.radio(
            "Detect objects on",
            ("Original image", "Dehazed image", "Both"),
            index=1,
            disabled=not detect,
        )
        conf = st.slider(
            "Detection confidence threshold", 0.05, 0.9, 0.25, 0.05, disabled=not detect
        )
        iou = st.slider(
            "Detection IoU threshold", 0.1, 0.9, 0.45, 0.05, disabled=not detect
        )

        st.markdown("---")
        st.caption(
            "Object detection uses YOLOv8n via `ultralytics`. "
            "If you see an error, install it inside your environment, e.g.:\n"
            "`python -m pip install --user ultralytics`"
        )

    if uploaded is None:
        st.info("Upload an image from the sidebar to get started.")
        return

    # Decode image bytes to BGR (OpenCV) and RGB (for display)
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    bgr_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if bgr_image is None:
        st.error("Could not read the uploaded image.")
        return

    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

    # Dataset, overview & analysis tabs
    dataset_tab, overview_tab, dehaze_tab, detect_tab, stats_tab = st.tabs(
        ["Dataset", "Overview", "Dehazing view", "Object detection", "Advanced stats"]
    )

    # ============================
    # Dataset tab (real sample view)
    # ============================

    with dataset_tab:
        st.markdown("### 📂 Dataset overview (sample from disk)")

        base_dir = Path(__file__).parent
        dataset_root = base_dir / "dataset_samples"
        hazy_dir = dataset_root / "hazy"
        clear_dir = dataset_root / "clear"

        st.caption(
            "This tab reads real image files from `dataset_samples/hazy` and "
            "`dataset_samples/clear` next to the dashboard script. "
            "For your presentation, copy a subset of your actual dataset there "
            "(for example 10–50 real hazy/clear pairs)."
        )

        if not dataset_root.exists():
            st.warning(
                f"Folder `{dataset_root}` not found.\n\n"
                "Create it and add two sub‑folders:\n"
                "- `dataset_samples/hazy`  → hazy input images\n"
                "- `dataset_samples/clear` → matching clear/ground‑truth images\n\n"
                "Use real images from the dataset you used in your project so this view "
                "shows genuine data during your presentation."
            )
        elif not hazy_dir.exists() or not clear_dir.exists():
            st.warning(
                "Expected sub‑folders `dataset_samples/hazy` and "
                "`dataset_samples/clear` were not found.\n\n"
                "Create them and place matching hazy/clear images with the same filenames."
            )
        else:
            hazy_files = _list_images(hazy_dir)
            clear_files = _list_images(clear_dir)

            if not hazy_files or not clear_files:
                st.warning(
                    "No images found in `dataset_samples/hazy` or `dataset_samples/clear`.\n\n"
                    "Add a few real image pairs from your dataset before the presentation."
                )
            else:
                clear_map = {p.name: p for p in clear_files}
                matched_pairs: list[tuple[Path, Path]] = []
                for hf in sorted(hazy_files):
                    if hf.name in clear_map:
                        matched_pairs.append((hf, clear_map[hf.name]))

                if not matched_pairs:
                    st.error(
                        "No matching filename pairs found between `hazy` and `clear` folders.\n\n"
                        "Make sure each hazy image has a clear image with the **same filename**."
                    )
                else:
                    total_pairs_sample = len(matched_pairs)

                    # Basic statistics from real files
                    res_counter: Counter[str] = Counter()
                    for hf, _ in matched_pairs:
                        img = cv2.imread(str(hf))
                        if img is None:
                            continue
                        h, w = img.shape[:2]
                        res_counter[f"{w}×{h}"] += 1

                    st.markdown("#### 📊 Sample subset statistics (from disk)")
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.metric("Sample pairs (real files)", total_pairs_sample)
                    with c2:
                        st.metric("Hazy images (sample)", len(hazy_files))
                    with c3:
                        st.metric("Clear images (sample)", len(clear_files))

                    if res_counter:
                        st.write("**Most common resolutions in this sample:**")
                        for res, cnt in res_counter.most_common(5):
                            st.write(f"- {res}: {cnt} images")

                    st.markdown("---")
                    st.markdown("#### 🖼️ Example hazy–clear pairs")

                    max_pairs_to_show = st.slider(
                        "Number of pairs to display",
                        1,
                        min(8, total_pairs_sample),
                        min(4, total_pairs_sample),
                    )

                    for hf, cf in matched_pairs[:max_pairs_to_show]:
                        col_left, col_right = st.columns(2)
                        with col_left:
                            st.caption(f"**Hazy** — {hf.name}")
                            img_hazy = cv2.imread(str(hf))
                            if img_hazy is not None:
                                img_hazy_rgb = cv2.cvtColor(img_hazy, cv2.COLOR_BGR2RGB)
                                st.image(img_hazy_rgb, use_column_width=True)
                        with col_right:
                            st.caption(f"**Clear (ground truth)** — {cf.name}")
                            img_clear = cv2.imread(str(cf))
                            if img_clear is not None:
                                img_clear_rgb = cv2.cvtColor(img_clear, cv2.COLOR_BGR2RGB)
                                st.image(img_clear_rgb, use_column_width=True)

                    st.info(
                        "During your presentation you can say:\n"
                        "- These are **real hazy/clear pairs** from the dataset used in this project.\n"
                        "- Each hazy image has a matching clear ground‑truth image with the same filename.\n"
                        "- The stats above (counts, resolutions) are computed directly from the files on disk."
                    )

    with overview_tab:
        st.markdown("#### Original image")
        st.image(rgb_image, use_column_width=True)

        gray = to_gray01(rgb_image)
        mean_intensity = float(np.mean(gray))
        std_intensity = float(np.std(gray))
        h, w = gray.shape

        o1, o2, o3 = st.columns(3)
        with o1:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.metric("Resolution", f"{w} × {h}")
            st.markdown("</div>", unsafe_allow_html=True)
        with o2:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.metric("Mean intensity", f"{mean_intensity:.3f}")
            st.markdown("</div>", unsafe_allow_html=True)
        with o3:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.metric("Intensity std. dev.", f"{std_intensity:.3f}")
            st.markdown("</div>", unsafe_allow_html=True)

    # ============================
    # Dehazing
    # ============================

    with dehaze_tab:
        st.markdown(
            f"<h4>Dehazed image ({algo})</h4>",
            unsafe_allow_html=True,
        )

        if algo == "Color Attenuation Prior":
            dehazed_rgb, depth_map, guided_depth, transmission = (
                dehaze_color_attenuation(bgr_image)
            )

            with st.container():
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("<div class='dehaze-card'>", unsafe_allow_html=True)
                    st.image(
                        dehazed_rgb, caption="Dehazed image", use_column_width=True
                    )
                    st.markdown("</div>", unsafe_allow_html=True)
                with c2:
                    st.markdown("<div class='dehaze-card'>", unsafe_allow_html=True)
                    st.pyplot(
                        plot_depth_like_map(depth_map, "Estimated depth map"),
                        clear_figure=True,
                    )
                    st.markdown("</div>", unsafe_allow_html=True)

            # Stats
            st.markdown("#### Dehazing statistics")
            before_gray = to_gray01(rgb_image)
            after_gray = to_gray01(dehazed_rgb)
            before_contrast = contrast_std(before_gray)
            after_contrast = contrast_std(after_gray)

            d_mean = float(np.mean(depth_map))
            d_std = float(np.std(depth_map))
            t_mean = float(np.mean(transmission))

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.metric("Mean depth", f"{d_mean:.3f}")
                st.markdown("</div>", unsafe_allow_html=True)
            with m2:
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.metric("Depth std. dev.", f"{d_std:.3f}")
                st.markdown("</div>", unsafe_allow_html=True)
            with m3:
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.metric("Mean transmission", f"{t_mean:.3f}")
                st.markdown("</div>", unsafe_allow_html=True)
            with m4:
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.metric(
                    "Contrast gain", f"{after_contrast/before_contrast:.2f}×"
                )
                st.markdown("</div>", unsafe_allow_html=True)

            with stats_tab:
                st.markdown("#### Intensity / depth distributions")
                hcol1, hcol2 = st.columns(2)
                with hcol1:
                    st.pyplot(
                        plot_histograms(rgb_image, dehazed_rgb), clear_figure=True
                    )
                with hcol2:
                    st.pyplot(
                        plot_depth_like_map(
                            guided_depth, "Guided / refined depth map"
                        ),
                        clear_figure=True,
                    )

        else:  # Dark Channel Prior
            dehazed_rgb, dark, t = dehaze_dark_channel(bgr_image)

            with st.container():
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("<div class='dehaze-card'>", unsafe_allow_html=True)
                    st.image(
                        dehazed_rgb, caption="Dehazed image", use_column_width=True
                    )
                    st.markdown("</div>", unsafe_allow_html=True)
                with c2:
                    st.markdown("<div class='dehaze-card'>", unsafe_allow_html=True)
                    st.pyplot(
                        plot_depth_like_map(dark, "Dark channel prior"),
                        clear_figure=True,
                    )
                    st.markdown("</div>", unsafe_allow_html=True)

            # Stats
            st.markdown("#### Dehazing statistics")
            before_gray = to_gray01(rgb_image)
            after_gray = to_gray01(dehazed_rgb)
            before_contrast = contrast_std(before_gray)
            after_contrast = contrast_std(after_gray)

            dark_mean = float(np.mean(dark))
            dark_min = float(np.min(dark))
            t_mean = float(np.mean(t))

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.metric("Mean dark-channel", f"{dark_mean:.3f}")
                st.markdown("</div>", unsafe_allow_html=True)
            with m2:
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.metric("Min dark-channel", f"{dark_min:.3f}")
                st.markdown("</div>", unsafe_allow_html=True)
            with m3:
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.metric("Mean transmission", f"{t_mean:.3f}")
                st.markdown("</div>", unsafe_allow_html=True)
            with m4:
                st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
                st.metric(
                    "Contrast gain", f"{after_contrast/before_contrast:.2f}×"
                )
                st.markdown("</div>", unsafe_allow_html=True)

            with stats_tab:
                st.markdown("#### Intensity / transmission distributions")
                hcol1, hcol2 = st.columns(2)
                with hcol1:
                    st.pyplot(
                        plot_histograms(rgb_image, dehazed_rgb), clear_figure=True
                    )
                with hcol2:
                    st.pyplot(
                        plot_depth_like_map(t, "Refined transmission map"),
                        clear_figure=True,
                    )

    # ============================
    # Object detection
    # ============================

    with detect_tab:
        if not detect:
            st.info("Enable **Run object detection** in the sidebar to use this view.")
            return

        st.markdown("#### Object detection")
        if not _YOLO_AVAILABLE:
            st.warning(
                "YOLO / `ultralytics` is not installed in this environment.\n\n"
                "Install it for your user account and restart the app:\n"
                "`python -m pip install --user ultralytics`"
            )
        else:
            cols = []
            if detect_target in ("Original image", "Both"):
                cols.append(("Original", rgb_image))
            if detect_target in ("Dehazed image", "Both"):
                # `dehazed_rgb` is defined inside the dehazing tab; recompute
                if algo == "Color Attenuation Prior":
                    dehazed_rgb, _, _, _ = dehaze_color_attenuation(bgr_image)
                else:
                    dehazed_rgb, _, _ = dehaze_dark_channel(bgr_image)
                cols.append(("Dehazed", dehazed_rgb))

            if not cols:
                st.info("Nothing selected to run detection on.")
                return

            det_cols = st.columns(len(cols))
            all_stats: Dict[str, int] = {}

            for (label, img), col in zip(cols, det_cols):
                with col:
                    st.markdown(f"**{label}**")
                    annotated, stats = run_object_detection(img, conf=conf, iou=iou)
                    if annotated is None:
                        st.error("Detection failed or model could not be loaded.")
                    else:
                        st.image(annotated, use_column_width=True)
                    for cls_name, count in stats.items():
                        all_stats[cls_name] = all_stats.get(cls_name, 0) + count

            if all_stats:
                st.markdown("#### Detected objects (total counts)")
                st.table(
                    {
                        "Class": list(all_stats.keys()),
                        "Count": list(all_stats.values()),
                    }
                )
            else:
                st.info("No objects detected with the current thresholds.")


if __name__ == "__main__":
    main()

