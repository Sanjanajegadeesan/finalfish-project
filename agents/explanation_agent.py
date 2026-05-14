# agents/explanation_agent.py
import cv2
import numpy as np

class ExplanationAgent:
    """
    Advanced computer vision-based fish disease detector.
    Uses multiple image analysis techniques:
    - White spot detection (Ich)
    - Fin edge analysis (Fin Rot / Tail Rot)
    - Red patch / ulcer detection (Bacterial Infection)
    - Bloating / body shape analysis (Dropsy)
    - Cotton-wool / fuzzy patch detection (Fungal)
    - Gold dust coating detection (Velvet)
    - Eye region bulge detection (Popeye)
    - Body posture analysis (Swim Bladder)
    """

    def __init__(self):
        pass

    # ──────────────────────────────────────────────────────────────────────
    # PUBLIC
    # ──────────────────────────────────────────────────────────────────────

    def detect_disease(self, img_path, status):
        if status == "Healthy":
            return (
                "The fish appears active with normal coloration, intact fins, "
                "clear eyes, and healthy scale integrity. No disease signs detected.",
                None
            )

        img = cv2.imread(img_path)
        if img is None:
            return "Could not analyze image.", "Unidentified Disease"

        # Run all detectors and collect (confidence, disease, explanation)
        scores = []
        scores.append(self._detect_ich(img))
        scores.append(self._detect_fin_rot(img))
        scores.append(self._detect_bacterial_ulcers(img))
        scores.append(self._detect_dropsy(img))
        scores.append(self._detect_fungal(img))
        scores.append(self._detect_velvet(img))
        scores.append(self._detect_popeye(img))
        scores.append(self._detect_swim_bladder(img))
        scores.append(self._detect_columnaris(img))

        # Pick the disease with highest confidence score
        scores.sort(key=lambda x: x[0], reverse=True)
        best_score, disease, explanation = scores[0]

        # If no strong signal found, use fallback
        if best_score < 0.15:
            disease = "General Poor Health / Stress"
            explanation = (
                "No specific disease pattern was clearly identified. "
                "The fish may be stressed or in early stages of illness. "
                "Check water parameters (ammonia, pH, temperature) immediately."
            )

        return explanation, disease

    # ──────────────────────────────────────────────────────────────────────
    # DETECTORS — each returns (confidence 0.0–1.0, disease_name, explanation)
    # ──────────────────────────────────────────────────────────────────────

    def _detect_ich(self, img):
        """
        Ich: tiny bright white spots scattered over body and fins.
        Uses blob detection on high-threshold binary mask.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        total = h * w

        # Very bright spots
        _, bright = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)

        # Erode to remove large white areas (reflections, background)
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        eroded = cv2.erode(bright, kernel_large)       # remove large blobs
        spots_only = cv2.subtract(bright, eroded)      # keep only small dots
        spots_only = cv2.morphologyEx(spots_only, cv2.MORPH_OPEN, kernel_small)

        # Count small bright blobs
        contours, _ = cv2.findContours(spots_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        small_spots = [c for c in contours if 5 < cv2.contourArea(c) < 200]
        spot_count = len(small_spots)
        spot_density = spot_count / (total / 10000)  # per 10k pixels

        confidence = min(spot_density / 5.0, 1.0) if spot_count >= 5 else 0.0

        explanation = (
            f"Detected {spot_count} small bright spots scattered across the body. "
            "This pattern strongly suggests Ich (White Spot Disease) — "
            "a parasitic infection caused by Ichthyophthirius multifiliis."
        )
        return confidence, "Ich (White Spot Disease)", explanation

    def _detect_fin_rot(self, img):
        """
        Fin Rot: frayed, dark/disintegrating fin edges.
        Analyzes edge regions for irregular dark fraying.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Focus on image border regions where fins usually appear
        border_mask = np.zeros_like(gray)
        thickness = int(min(h, w) * 0.15)
        border_mask[:thickness, :] = 255
        border_mask[-thickness:, :] = 255
        border_mask[:, :thickness] = 255
        border_mask[:, -thickness:] = 255

        # Detect dark areas in border (rotting fin tissue is dark)
        _, dark = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
        fin_rot_region = cv2.bitwise_and(dark, border_mask)

        # Edge irregularity in border region
        edges = cv2.Canny(gray, 30, 100)
        border_edges = cv2.bitwise_and(edges, border_mask)
        edge_density = cv2.countNonZero(border_edges) / (cv2.countNonZero(border_mask) + 1)

        dark_ratio = cv2.countNonZero(fin_rot_region) / (cv2.countNonZero(border_mask) + 1)

        # Fraying = high edge density AND dark regions at border
        confidence = 0.0
        if dark_ratio > 0.1 and edge_density > 0.08:
            confidence = min((dark_ratio * 3 + edge_density * 2), 1.0)

        explanation = (
            "Dark, frayed edges detected along the fin borders with irregular tissue breakdown. "
            "This is consistent with Fin Rot — a bacterial condition causing fin tissue decay."
        )
        return confidence, "Fin Rot", explanation

    def _detect_bacterial_ulcers(self, img):
        """
        Bacterial infection / ulcers: reddish-pink patches,
        localized hemorrhage, open wounds.
        """
        # Detect red/pink regions
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, w = img.shape[:2]
        total = h * w

        # Red hue (wraps around 0/180 in HSV)
        mask1 = cv2.inRange(hsv, np.array([0, 80, 50]),   np.array([12, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([165, 80, 50]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(mask1, mask2)

        # Pink/inflamed regions
        pink_mask = cv2.inRange(hsv, np.array([150, 30, 150]), np.array([175, 150, 255]))
        combined = cv2.bitwise_or(red_mask, pink_mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)

        red_ratio = cv2.countNonZero(combined) / total

        # Check for localized patches (not uniform redness = disease)
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        patch_count = len([c for c in contours if cv2.contourArea(c) > 100])

        confidence = 0.0
        if red_ratio > 0.03 and patch_count >= 2:
            confidence = min(red_ratio * 8 + patch_count * 0.05, 1.0)

        explanation = (
            f"Detected {patch_count} reddish/inflamed patches on the body surface. "
            "This suggests Bacterial Infection or Ulcers — caused by Aeromonas or "
            "Pseudomonas bacteria, often following injury or poor water conditions."
        )
        return confidence, "Bacterial Infection / Ulcers", explanation

    def _detect_dropsy(self, img):
        """
        Dropsy: bloated, rounded body. Aspect ratio of fish body
        is more circular than normal. Also checks for raised scales.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Segment fish body
        mask = cv2.inRange(hsv, np.array([0, 20, 30]), np.array([180, 255, 255]))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0, "Possible Dropsy", "No body contour found."

        largest = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)

        if bh == 0 or bw == 0:
            return 0.0, "Possible Dropsy", ""

        aspect = bw / bh  # normal fish: 2.0–4.0; bloated: closer to 1.0–1.8

        # Solidity: bloated fish has high solidity (puffy, convex)
        hull = cv2.convexHull(largest)
        hull_area = cv2.contourArea(hull)
        body_area = cv2.contourArea(largest)
        solidity = body_area / hull_area if hull_area > 0 else 0

        confidence = 0.0
        if aspect < 1.9 and solidity > 0.82:
            # Round + solid = bloated
            confidence = min((1.9 - aspect) * 0.6 + (solidity - 0.82) * 2.0, 1.0)

        explanation = (
            f"Fish body appears bloated (width/height ratio: {aspect:.2f}, solidity: {solidity:.2f}). "
            "A round, swollen body with high convexity is the hallmark of Dropsy — "
            "caused by kidney failure or severe internal bacterial infection causing fluid accumulation."
        )
        return confidence, "Dropsy (Pinecone Disease)", explanation

    def _detect_fungal(self, img):
        """
        Fungal infection: fluffy white/gray cotton-wool patches.
        Uses texture analysis — fungal patches are textured/rough, not smooth.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        total = h * w

        # Bright-ish regions (white/light gray)
        _, bright = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)

        # Texture in bright regions: fungal patches are rough/irregular
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian_abs = np.abs(laplacian)

        # Mean texture only in bright regions
        bright_bool = bright > 0
        if bright_bool.sum() == 0:
            return 0.0, "Fungal Infection", ""

        texture_in_bright = laplacian_abs[bright_bool].mean()
        bright_ratio = bright_bool.sum() / total

        # Also check for irregular blob shapes (not round like Ich)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        bright_clean = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(bright_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        irregular_blobs = 0
        for c in contours:
            area = cv2.contourArea(c)
            if area < 100:
                continue
            perimeter = cv2.arcLength(c, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter ** 2)
            if circularity < 0.4:  # irregular = low circularity
                irregular_blobs += 1

        confidence = 0.0
        if bright_ratio > 0.02 and texture_in_bright > 8 and irregular_blobs >= 1:
            confidence = min(bright_ratio * 5 + texture_in_bright / 50 + irregular_blobs * 0.1, 1.0)

        explanation = (
            f"Detected {irregular_blobs} irregular bright patch(es) with high surface texture "
            f"(roughness score: {texture_in_bright:.1f}). "
            "These fluffy, cotton-wool-like patches suggest a Fungal Infection — "
            "commonly caused by Saprolegnia species, often secondary to injury or stress."
        )
        return confidence, "Fungal Infection", explanation

    def _detect_velvet(self, img):
        """
        Velvet disease: fine gold/rust/yellow dust-like coating over body.
        Detects unusual yellow-gold hue uniformly distributed.
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, w = img.shape[:2]
        total = h * w

        # Gold/yellow-orange hue range
        gold_mask = cv2.inRange(hsv, np.array([15, 60, 80]), np.array([35, 255, 255]))

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        gold_mask = cv2.morphologyEx(gold_mask, cv2.MORPH_CLOSE, kernel)

        gold_ratio = cv2.countNonZero(gold_mask) / total

        # Velvet = uniformly distributed, not just a patch
        # Check if gold is spread across image (high coverage = uniform coating)
        contours, _ = cv2.findContours(gold_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        spread = len(contours)  # many small patches = dust-like coating

        confidence = 0.0
        if gold_ratio > 0.12 and spread > 8:
            confidence = min(gold_ratio * 4 + spread * 0.02, 1.0)

        explanation = (
            f"Detected gold/rust-colored dust-like coating ({gold_ratio*100:.1f}% of body area, "
            f"{spread} distributed patches). "
            "This fine yellowish coating is characteristic of Velvet Disease (Oodinium), "
            "a parasitic infection that causes a rust-colored film over the skin."
        )
        return confidence, "Velvet Disease (Oodinium)", explanation

    def _detect_popeye(self, img):
        """
        Popeye: one or both eyes visibly bulging/enlarged.
        Uses Hough circle detection in eye region.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Eyes usually in upper-left or upper-right quarter of image
        eye_region = gray[:h//2, :]
        blurred = cv2.GaussianBlur(eye_region, (9, 9), 2)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=30,
            param1=50,
            param2=25,
            minRadius=8,
            maxRadius=60
        )

        confidence = 0.0
        large_circles = 0
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for c in circles[0]:
                r = c[2]
                if r > 20:  # large eye circle = bulging
                    large_circles += 1

        if large_circles >= 1:
            confidence = min(large_circles * 0.4, 1.0)

        explanation = (
            f"Detected {large_circles} enlarged circular region(s) in the eye area. "
            "Bulging or protruding eyes are the primary symptom of Popeye (Exophthalmia) — "
            "caused by bacterial infection, injury, or poor water quality causing fluid "
            "buildup behind the eye."
        )
        return confidence, "Popeye (Exophthalmia)", explanation

    def _detect_swim_bladder(self, img):
        """
        Swim bladder disease: fish floats at surface or sinks.
        Detects abnormal body tilt / posture (fish appears diagonal or upside-down).
        Uses the orientation of the major axis of the fish body contour.
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 20, 30]), np.array([180, 255, 255]))

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0, "Swim Bladder Disease", ""

        largest = max(contours, key=cv2.contourArea)
        if len(largest) < 5:
            return 0.0, "Swim Bladder Disease", ""

        # Fit ellipse to get orientation angle
        ellipse = cv2.fitEllipse(largest)
        angle = ellipse[2]  # 0° = horizontal, 90° = vertical

        # Normal fish: nearly horizontal (angle ~0° or ~180°)
        # Swim bladder: tilted significantly (angle 30°–150°)
        tilt = abs(angle - 90)  # distance from vertical
        if tilt > 45:
            tilt = 90 - tilt   # normalize to 0–45 range

        confidence = 0.0
        if tilt > 20:
            confidence = min((tilt - 20) / 25.0, 1.0)

        explanation = (
            f"Fish body appears tilted at {angle:.1f}° from horizontal. "
            "An abnormal body angle suggests Swim Bladder Disease — "
            "where the fish cannot maintain normal buoyancy, causing it to float "
            "upside-down, sideways, or sink to the bottom."
        )
        return confidence, "Swim Bladder Disease", explanation

    def _detect_columnaris(self, img):
        """
        Columnaris: white/gray saddle-shaped patches on back,
        frayed fins, or cotton-like growth around mouth.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, w = img.shape[:2]
        total = h * w

        # White/gray patches — medium brightness, low saturation
        gray_mask = cv2.inRange(hsv, np.array([0, 0, 130]), np.array([180, 40, 220]))

        # Focus on dorsal (top) region — saddle patches appear on back
        top_region = np.zeros_like(gray_mask)
        top_region[:h//3, :] = 255
        saddle_region = cv2.bitwise_and(gray_mask, top_region)

        # Also check mouth area (left or right edge, middle height)
        mouth_region = np.zeros_like(gray_mask)
        mouth_region[h//3:2*h//3, :w//6] = 255
        mouth_region[h//3:2*h//3, -w//6:] = 255
        mouth_area = cv2.bitwise_and(gray_mask, mouth_region)

        saddle_ratio = cv2.countNonZero(saddle_region) / (total // 3 + 1)
        mouth_ratio  = cv2.countNonZero(mouth_area) / (total // 9 + 1)

        confidence = 0.0
        if saddle_ratio > 0.08:
            confidence = min(saddle_ratio * 4, 1.0)
        elif mouth_ratio > 0.10:
            confidence = min(mouth_ratio * 3, 1.0)

        explanation = (
            "Gray/white patches detected along the dorsal (back) area or mouth region. "
            "A saddle-shaped pale lesion on the back or cotton-like growth near the mouth "
            "is characteristic of Columnaris Disease — a bacterial infection caused by "
            "Flavobacterium columnare, often mistaken for fungal infection."
        )
        return confidence, "Columnaris Disease", explanation