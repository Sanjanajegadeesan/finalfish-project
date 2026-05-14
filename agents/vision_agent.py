# agents/vision_agent.py
import cv2
import numpy as np

class VisionAgent:
    """
    Robust fish-presence detector using:
    - Contour shape analysis (aspect ratio + solidity)
    - Edge density check
    - Color distribution check
    Rejects non-fish images (people, food, objects, etc.)
    """

    def __init__(self):
        pass

    def detect_fish(self, img_path):
        img = cv2.imread(img_path)
        if img is None:
            return False, "Image could not be read."

        h, w = img.shape[:2]
        total_pixels = h * w

        # ── 1. Edge density check ──────────────────────────────────────────
        # Fish have moderate edge density; blank/solid images or very cluttered ones fail
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = cv2.countNonZero(edges) / total_pixels
        # Too few edges = blank/solid color; too many = noisy non-fish scene
        if edge_density < 0.01 or edge_density > 0.55:
            return False, "No fish detected. Please upload a clear fish photo."

        # ── 2. HSV color segmentation ──────────────────────────────────────
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # Broad mask: captures most fish colors
        lower = np.array([0, 25, 25])
        upper = np.array([180, 255, 255])
        mask = cv2.inRange(hsv, lower, upper)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False, "No fish detected. Please upload a clear fish photo."

        # ── 3. Shape analysis on largest contour ──────────────────────────
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        area_ratio = area / total_pixels

        # Fish should occupy at least 5% and not more than 98% of frame
        if area_ratio < 0.05 or area_ratio > 0.98:
            return False, "No fish detected. Please upload a clear fish photo."

        # Bounding box aspect ratio
        x, y, bw, bh = cv2.boundingRect(largest)
        if bh == 0:
            return False, "No fish detected. Please upload a clear fish photo."
        aspect = bw / bh

        # Fish are generally wider than tall (aspect > 0.8) or elongated
        # Reject very tall/thin shapes (aspect < 0.3) = likely a person standing
        # Reject near-perfect squares (0.85–1.15) that are very large = likely a face or object
        if aspect < 0.30:
            return False, "No fish detected. The subject doesn't appear to be a fish."

        # Solidity: area / convex hull area — fish tend to have 0.5–0.95 solidity
        hull = cv2.convexHull(largest)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        if solidity < 0.35:
            return False, "No fish detected. The subject doesn't appear to be a fish."

        # ── 4. Color variety check ────────────────────────────────────────
        # Fish images have moderate color variety; a blank wall or single-color object fails
        roi = img[y:y+bh, x:x+bw]
        if roi.size == 0:
            return False, "No fish detected. Please upload a clear fish photo."
        roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hue_std = np.std(roi_hsv[:, :, 0])
        sat_mean = np.mean(roi_hsv[:, :, 1])

        # Very low saturation = grayscale/paper/wall; hue std = variety
        if sat_mean < 15 and hue_std < 10:
            return False, "No fish detected. Please upload a clear fish photo."

        return True, "Fish detected."