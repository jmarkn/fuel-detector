import cv2
import numpy as np
from loguru import logger

class BallDetector:
    def __init__(self, config, debug=False):
        """
        config: dict containing detection parameters
        """
        self.config = config
        self.debug = debug

    def _zone_label(self, x, y, zones):
        """Return which zone a point falls in, or 'NONE'."""
        for name, rect in zones.items():
            if rect is not None:
                rx, ry, rw, rh = rect
                if rx <= x <= rx + rw and ry <= y <= ry + rh:
                    return name.replace('_zone', '').upper()
        return "NONE"

    def detect(self, frame, return_mask=False, zones=None):
        """
        Detect yellow balls in the frame.
        Returns: 
          if return_mask is False: list of (cx, cy, radius, area)
          if return_mask is True: (detections, binary_mask)
        """
        if frame is None:
            return []

        # Gaussian Blur to smooth out specular highlights and noise
        blur_size = self.config.get("blur_size", 5)
        if blur_size % 2 == 0: blur_size += 1 # Must be odd
        blurred = cv2.GaussianBlur(frame, (blur_size, blur_size), 0)

        # Convert to HSV
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Threshold for yellow
        lower = np.array(self.config.get("hsv_yellow_lower", [20, 100, 100]))
        upper = np.array(self.config.get("hsv_yellow_upper", [35, 255, 255]))
        mask = cv2.inRange(hsv, lower, upper)

        # Morphological operations to clean up noise
        morph_kernel_size = self.config.get("morph_kernel_size", 2)
        kernel = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Optional: Dilation to help close small holes inside the ball
        dilate_iters = self.config.get("dilation_iterations", 1)
        if dilate_iters > 0:
            mask = cv2.dilate(mask, kernel, iterations=dilate_iters)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        min_area = self.config.get("min_ball_area", 500)
        max_area = self.config.get("max_ball_area", 50000)
        min_circularity = self.config.get("min_circularity", 0.6)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if min_area < area < max_area:
                perimeter = cv2.arcLength(cnt, True)
                if perimeter == 0:
                    continue
                circularity = 4 * np.pi * (area / (perimeter * perimeter))
                
                if circularity > min_circularity:
                    (x, y), radius = cv2.minEnclosingCircle(cnt)
                    detections.append((int(x), int(y), int(radius), int(area)))
                elif self.debug:
                    (x, y), _ = cv2.minEnclosingCircle(cnt)
                    zone = self._zone_label(int(x), int(y), zones or {})
                    if zone != "NONE":
                        logger.debug(f"Rejected circularity: zone={zone} pos=({int(x)},{int(y)}) area={area:.0f} circ={circularity:.3f} (min={min_circularity})")
            elif self.debug and area > 0:
                (x, y), _ = cv2.minEnclosingCircle(cnt)
                zone = self._zone_label(int(x), int(y), zones or {})
                if zone != "NONE":
                    if area <= min_area:
                        logger.debug(f"Rejected too small: zone={zone} pos=({int(x)},{int(y)}) area={area:.0f} (min={min_area})")
                    elif area >= max_area:
                        logger.debug(f"Rejected too large: zone={zone} pos=({int(x)},{int(y)}) area={area:.0f} (max={max_area})")

        if return_mask:
            return detections, mask
        return detections
