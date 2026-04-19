"""
Robust Image Dehazing Module
Improved algorithms with adaptive parameters for natural, artifact-free results
"""

import cv2
import numpy as np


def guided_filter(I, P, r, eps):
    """
    Fast Guided Filter implementation using OpenCV for better performance
    """
    # Convert to float64 for OpenCV boxFilter
    I = I.astype(np.float64)
    P = P.astype(np.float64)
    
    # Use OpenCV boxFilter which is much faster than scipy convolve2d
    mean_I = cv2.boxFilter(I, cv2.CV_64F, (r, r))
    mean_P = cv2.boxFilter(P, cv2.CV_64F, (r, r))
    
    corr_I = cv2.boxFilter(I * I, cv2.CV_64F, (r, r))
    corr_IP = cv2.boxFilter(I * P, cv2.CV_64F, (r, r))
    
    var_I = corr_I - mean_I * mean_I
    cov_IP = corr_IP - mean_I * mean_P
    
    a = cov_IP / (var_I + eps)
    b = mean_P - a * mean_I
    
    mean_a = cv2.boxFilter(a, cv2.CV_64F, (r, r))
    mean_b = cv2.boxFilter(b, cv2.CV_64F, (r, r))
    
    q = mean_a * I + mean_b
    return q


def estimate_haze_level(img):
    """
    Estimate haze level in image to adaptively adjust parameters
    Returns: haze_score (0-1), where 1 is very hazy
    """
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if len(img.shape) == 3 else img
    gray = gray.astype(np.float32) / 255.0
    
    # Compute dark channel (simplified)
    b, g, r = cv2.split(img) if len(img.shape) == 3 else (gray, gray, gray)
    dark_channel = np.minimum(np.minimum(r, g), b)
    
    # Haze is indicated by high brightness in dark channel
    # and low contrast
    brightness = np.mean(dark_channel)
    contrast = np.std(gray)
    
    # Normalize to 0-1
    haze_score = min(1.0, brightness * (1.0 - contrast * 2))
    return max(0.0, haze_score)


def dark_channel_prior(img, patch_size=15):
    """Compute dark channel prior"""
    if len(img.shape) == 2:
        return img
    b, g, r = cv2.split(img)
    dc = cv2.min(cv2.min(r, g), b)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark = cv2.erode(dc, kernel)
    return dark


def estimate_atmospheric_light(img, dark, top_percent=0.1):
    """Estimate atmospheric light more robustly"""
    h, w = img.shape[:2]
    imsz = h * w
    numpx = int(max(np.floor(imsz * top_percent / 100), 1))
    
    darkvec = dark.reshape(imsz, 1)
    imvec = img.reshape(imsz, 3)
    
    indices = darkvec.argsort()
    indices = indices[imsz - numpx:]
    
    # Use median instead of mean for more robust estimation
    top_pixels = imvec[indices]
    A = np.median(top_pixels, axis=0).reshape(1, 3)
    
    # Ensure atmospheric light is reasonable
    A = np.clip(A, 0.7, 0.99)
    return A


def estimate_transmission(img, A, patch_size=15, omega=0.95):
    """Estimate transmission map"""
    im3 = np.empty(img.shape, img.dtype)
    
    for ind in range(3):
        im3[:, :, ind] = img[:, :, ind] / (A[0, ind] + 1e-8)
    
    transmission = 1 - omega * dark_channel_prior(im3, patch_size)
    return np.clip(transmission, 0.05, 0.95)


def refine_transmission(img, transmission, r=60, eps=0.0001):
    """Refine transmission map using guided filter"""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
    gray = np.float64(gray) / 255.0
    t = guided_filter(gray, transmission, r, eps)
    return np.clip(t, 0.05, 0.95)


def recover_image(img, transmission, A, t_min=0.1):
    """Recover dehazed image with better color preservation"""
    res = np.empty(img.shape, img.dtype)
    transmission = np.maximum(transmission, t_min)
    
    for ind in range(3):
        res[:, :, ind] = (img[:, :, ind] - A[0, ind]) / transmission + A[0, ind]
    
    return res


def dehaze_dark_channel_prior(img_rgb, patch_size=15, omega=0.95, t_min=0.1, refine=True, return_intermediates=False):
    """
    Improved Dark Channel Prior dehazing with adaptive parameters
    """
    # Convert to float and normalize
    img = img_rgb.astype(np.float64) / 255.0
    
    # Estimate haze level
    haze_level = estimate_haze_level(img_rgb)
    
    # Store original parameters
    original_omega = omega
    original_t_min = t_min
    
    # Adapt parameters based on haze level
    if haze_level < 0.3:
        # Light haze - be conservative
        omega = 0.85
        t_min = 0.2
    elif haze_level > 0.7:
        # Heavy haze - can be more aggressive
        omega = 0.98
        t_min = 0.08
    
    # Compute dark channel
    dark = dark_channel_prior(img, patch_size)
    
    # Estimate atmospheric light
    A = estimate_atmospheric_light(img, dark)
    
    # Estimate transmission
    te = estimate_transmission(img, A, patch_size, omega)
    
    # Refine transmission
    if refine:
        img_uint8 = (img * 255).astype(np.uint8)
        t = refine_transmission(img_uint8, te, r=60, eps=0.0001)
    else:
        t = te
    
    # Recover image
    J = recover_image(img, t, A, t_min)
    
    # Clip to valid range
    J = np.clip(J, 0, 1)
    
    # Preserve original color characteristics
    original_mean = np.mean(img, axis=(0, 1))
    result_mean = np.mean(J, axis=(0, 1))
    
    # Adjust to maintain similar brightness
    brightness_ratio = original_mean / (result_mean + 1e-8)
    brightness_ratio = np.clip(brightness_ratio, 0.8, 1.2)  # Limit adjustment
    
    J = J * brightness_ratio
    J = np.clip(J, 0, 1)
    
    if return_intermediates:
        params = {
            'haze_level': haze_level,
            'omega': omega,
            'original_omega': original_omega,
            't_min': t_min,
            'original_t_min': original_t_min,
            'patch_size': patch_size,
            'atmospheric_light': A[0].tolist(),
            'refine': refine,
            'mean_transmission': float(np.mean(t)),
            'min_transmission': float(np.min(t)),
            'max_transmission': float(np.max(t))
        }
        intermediates = {
            'dark_channel': dark,
            'transmission_estimate': te,
            'transmission_refined': t
        }
        return J, t, A, params, intermediates
    
    return J, t, A


def local_minima_filter(D, r=15):
    """Compute local minima of depth map efficiently using morphological operations"""
    # Use morphological operations for efficiency (much faster than nested loops)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (r, r))
    LM = cv2.erode(D, kernel)
    return LM


def dehaze_color_attenuation(img_rgb, r=8, eps=0.04, beta=1.0, return_intermediates=False):
    """
    Improved Color Attenuation Prior with better parameter handling
    """
    # Convert BGR to RGB and HSV
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    I = img_rgb / 255.0
    
    # Split to HSV
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    V = V / 255.0
    S = S / 255.0
    
    # Calculate depth map using linear model (Zhu et al.)
    theta_0 = 0.121779
    theta_1 = 0.959710
    theta_2 = -0.780245
    sigma = 0.041337
    
    # Use deterministic approach
    np.random.seed(42)
    epsilon = np.random.normal(0, sigma, H.shape)
    D = theta_0 + theta_1 * V + theta_2 * S + epsilon
    D = np.maximum(D, 0.01)
    
    # Local minima of depth map
    LMD = local_minima_filter(D, r=15)
    
    # Guided filtering
    GD = guided_filter(D, LMD, r, eps)
    
    # Estimate atmospheric light from haziest regions
    flat_indices = np.argsort(GD, axis=None)
    R, C = GD.shape
    num_top = max(1, int(np.round(0.001 * R * C)))
    top_indices_flat = flat_indices[-num_top:]
    top_indices = np.unravel_index(top_indices_flat, GD.shape)
    
    # Get atmospheric light
    V_full = V * 255.0
    V_top = V_full[top_indices]
    max_v_flat_idx = top_indices_flat[np.argmax(V_top)]
    max_v_index = np.unravel_index(max_v_flat_idx, GD.shape)
    A = I[max_v_index[0], max_v_index[1], :]
    
    # Ensure A is reasonable
    A = np.clip(A, 0.7, 0.99)
    
    # Compute transmission with adaptive beta based on haze
    haze_level = estimate_haze_level(img_rgb)
    original_beta = beta
    adaptive_beta = beta * (0.8 + 0.4 * haze_level)  # Adjust based on haze
    
    transmission = np.minimum(np.maximum(np.exp(-1 * adaptive_beta * GD), 0.15), 0.9)
    transmission3 = np.zeros(I.shape)
    transmission3[:, :, 0] = transmission
    transmission3[:, :, 1] = transmission
    transmission3[:, :, 2] = transmission
    
    # Recover image
    J = np.zeros_like(I)
    for c in range(3):
        J[:, :, c] = (I[:, :, c] - A[c]) / (transmission3[:, :, c] + 1e-8) + A[c]
    
    # Clip and normalize more carefully
    J = np.clip(J, 0, 1)
    
    # Preserve color characteristics
    original_mean = np.mean(I, axis=(0, 1))
    result_mean = np.mean(J, axis=(0, 1))
    brightness_ratio = original_mean / (result_mean + 1e-8)
    brightness_ratio = np.clip(brightness_ratio, 0.85, 1.15)
    
    J = J * brightness_ratio
    J = np.clip(J, 0, 1)
    
    if return_intermediates:
        params = {
            'haze_level': haze_level,
            'beta': adaptive_beta,
            'original_beta': original_beta,
            'r': r,
            'eps': eps,
            'atmospheric_light': A.tolist(),
            'theta_0': theta_0,
            'theta_1': theta_1,
            'theta_2': theta_2,
            'mean_depth': float(np.mean(GD)),
            'mean_transmission': float(np.mean(transmission)),
            'min_transmission': float(np.min(transmission)),
            'max_transmission': float(np.max(transmission))
        }
        intermediates = {
            'depth_map': D,
            'depth_map_filtered': GD,
            'transmission': transmission
        }
        return J, GD, A, params, intermediates
    
    return J, GD, A


def enhance_image_subtle(img):
    """
    Subtle enhancement that preserves natural appearance
    """
    # Convert to LAB for better color preservation
    img_uint8 = (img * 255).astype(np.uint8)
    lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    # Very gentle CLAHE - only slight contrast improvement
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    
    # Merge channels
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
    
    # Convert back to float
    enhanced = enhanced.astype(np.float32) / 255.0
    
    # Very subtle gamma correction
    gamma = 0.98
    enhanced = np.power(enhanced, gamma)
    
    # Blend with original to preserve natural look (70% enhanced, 30% original)
    enhanced = 0.7 * enhanced + 0.3 * img
    
    return np.clip(enhanced, 0.0, 1.0)


def dehaze_image(img_rgb, method='both', enhance=True, return_details=False):
    """
    Main dehazing function with improved robustness
    Args:
        img_rgb: Input image in RGB format (numpy array, 0-255)
        method: 'dcp', 'cap', or 'both'
        enhance: Whether to apply subtle post-processing enhancement
        return_details: Whether to return parameters and intermediate results
    Returns:
        Dehazed image(s) in RGB format (numpy array, 0-1)
        If return_details=True, also returns parameters and intermediates
    """
    # Check if image is actually hazy
    haze_level = estimate_haze_level(img_rgb)
    
    # If image is not hazy, return original with minimal processing
    if haze_level < 0.15:
        result = (img_rgb / 255.0).astype(np.float32)
        if enhance:
            result = enhance_image_subtle(result)
        if return_details:
            return {
                'dcp': result, 
                'cap': result, 
                'combined': result
            }, {
                'haze_level': haze_level,
                'message': 'Image has low haze level, minimal processing applied'
            }, {}
        return {'dcp': result, 'cap': result, 'combined': result}
    
    results = {}
    params = {}
    intermediates = {}
    
    if method in ['dcp', 'both']:
        # Dark Channel Prior
        if return_details:
            dcp_result, t, A, dcp_params, dcp_intermediates = dehaze_dark_channel_prior(
                img_rgb, 
                patch_size=15, 
                omega=0.95, 
                t_min=0.12,  # More conservative
                refine=True,
                return_intermediates=True
            )
            params['dcp'] = dcp_params
            intermediates['dcp'] = dcp_intermediates
        else:
            dcp_result, t, A = dehaze_dark_channel_prior(
                img_rgb, 
                patch_size=15, 
                omega=0.95, 
                t_min=0.12,
                refine=True
            )
        
        if enhance:
            dcp_result = enhance_image_subtle(dcp_result)
        
        results['dcp'] = dcp_result
    
    if method in ['cap', 'both']:
        # Color Attenuation Prior
        if return_details:
            cap_result, depth_map, A, cap_params, cap_intermediates = dehaze_color_attenuation(
                img_rgb,
                r=8,
                eps=0.04,
                beta=0.9,  # More conservative
                return_intermediates=True
            )
            params['cap'] = cap_params
            intermediates['cap'] = cap_intermediates
        else:
            cap_result, depth_map, A = dehaze_color_attenuation(
                img_rgb,
                r=8,
                eps=0.04,
                beta=0.9
            )
        
        if enhance:
            cap_result = enhance_image_subtle(cap_result)
        
        results['cap'] = cap_result
    
    if method == 'both':
        # Smart combination - weight based on quality
        # DCP is usually more reliable, so give it more weight
        combined = (results['dcp'] * 0.6 + results['cap'] * 0.4)
        combined = np.clip(combined, 0, 1)
        
        if enhance:
            combined = enhance_image_subtle(combined)
        
        results['combined'] = combined
    
    if return_details:
        return results, params, intermediates
    
    return results
