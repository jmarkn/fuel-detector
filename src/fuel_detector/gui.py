import cv2
import numpy as np
from loguru import logger

class ConfigGUI:
    def __init__(self, config, window_name="FRC Ball Counter", detector=None):
        self.config = config
        self.window_name = window_name
        self.detector = detector
        self.roi_points = []
        self.current_roi = None # [x, y, w, h]
        self.in_zone = None
        self.out_zone = None
        self.selecting = "IN" # "IN", "OUT", or "DONE"
        self.tuning_window_name = "HSV Tuning"
        self.mouse_pos = (0, 0)
        self.dragging = False

    def create_tuning_window(self):
        """Creates the HSV trackbar window."""
        cv2.namedWindow(self.tuning_window_name)
        h_min, s_min, v_min = self.config.get("hsv_yellow_lower", [20, 100, 100])
        h_max, s_max, v_max = self.config.get("hsv_yellow_upper", [35, 255, 255])

        def nothing(x): pass
        cv2.createTrackbar("H Min", self.tuning_window_name, h_min, 179, nothing)
        cv2.createTrackbar("S Min", self.tuning_window_name, s_min, 255, nothing)
        cv2.createTrackbar("V Min", self.tuning_window_name, v_min, 255, nothing)
        cv2.createTrackbar("H Max", self.tuning_window_name, h_max, 179, nothing)
        cv2.createTrackbar("S Max", self.tuning_window_name, s_max, 255, nothing)
        cv2.createTrackbar("V Max", self.tuning_window_name, v_max, 255, nothing)

    def update_config_from_trackbars(self):
        """Reads trackbar values and updates the config dict."""
        self.config["hsv_yellow_lower"] = [
            cv2.getTrackbarPos("H Min", self.tuning_window_name),
            cv2.getTrackbarPos("S Min", self.tuning_window_name),
            cv2.getTrackbarPos("V Min", self.tuning_window_name)
        ]
        self.config["hsv_yellow_upper"] = [
            cv2.getTrackbarPos("H Max", self.tuning_window_name),
            cv2.getTrackbarPos("S Max", self.tuning_window_name),
            cv2.getTrackbarPos("V Max", self.tuning_window_name)
        ]

    def mouse_callback(self, event, x, y, flags, param):
        self.mouse_pos = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.roi_points = [(x, y)]
            self.dragging = True
            logger.debug(f"ROI Start at ({x}, {y})")
        elif event == cv2.EVENT_LBUTTONUP:
            if not self.dragging:
                return
            
            self.dragging = False
            self.roi_points.append((x, y))
            logger.debug(f"ROI End at ({x}, {y})")
            
            if len(self.roi_points) >= 2:
                x1, y1 = self.roi_points[0]
                x2, y2 = self.roi_points[1]
                self.current_roi = [min(x1, x2), min(y1, y2), abs(x1 - x2), abs(y1 - y2)]
                
                # Check for tiny/accidental boxes
                if self.current_roi[2] < 5 or self.current_roi[3] < 5:
                    logger.warning("Zone too small, try drawing a larger box.")
                    return

                if self.selecting == "IN":
                    self.in_zone = self.current_roi
                    logger.info(f"IN Zone set to: {self.in_zone}")
                    self.selecting = "OUT"
                elif self.selecting == "OUT":
                    self.out_zone = self.current_roi
                    logger.info(f"OUT Zone set to: {self.out_zone}")
                    self.selecting = "DONE"

    def run_calibration(self, frame):
        """
        Runs the calibration UI.
        """
        if frame is None:
            return self.config, None
        
        # Reset selection state
        self.selecting = "IN"
        self.in_zone = None
        self.out_zone = None
        self.dragging = False
        self.roi_points = []
        self.mouse_pos = (0, 0)

        # 1. Create tuning window FIRST (so it ends up behind)
        self.create_tuning_window()

        # 2. Force focus on the calibration window for macOS
        cv2.destroyWindow(self.window_name) # Destroy if it existed
        cv2.namedWindow(self.window_name)   # Recreate to force it to front
        cv2.imshow(self.window_name, frame)  
        cv2.waitKey(200)  # Let macOS fully create and focus the window

        # 3. Now attach mouse callback (window is focused and ready)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)


        logger.info("Calibration started. Drag IN zone (Red), then OUT zone (Green). Press ENTER to save.")

        show_mask = False
        
        while True:
            display_frame = frame.copy()
            self.update_config_from_trackbars()
            if self.detector:
                self.detector.config = self.config

            # 1. Run detection
            if self.detector:
                detections, mask = self.detector.detect(frame, return_mask=True)
            else:
                detections, mask = [], np.zeros(frame.shape[:2], dtype=np.uint8)
            if show_mask:
                display_frame = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

            # 2. Draw detections
            for (cx, cy, r, _) in detections:
                cv2.circle(display_frame, (cx, cy), r, (0, 255, 255), 2)

            # 3. Draw instructions
            msg = f"STEP: Select {self.selecting} Zone" if self.selecting != "DONE" else "FINISH: Press ENTER"
            cv2.putText(display_frame, msg, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # 4. Draw current zones
            if self.in_zone:
                x, y, w, h = self.in_zone
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            if self.out_zone:
                x, y, w, h = self.out_zone
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # 5. Draw preview box if dragging
            if self.dragging and self.roi_points:
                x1, y1 = self.roi_points[0]
                x2, y2 = self.mouse_pos
                color = (0, 0, 255) if self.selecting == "IN" else (0, 255, 0)
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)

            cv2.imshow(self.window_name, display_frame)

            key = cv2.waitKey(20) & 0xFF
            if key == 13: # ENTER
                break
            if key == 27: # ESC
                return None, None
            if key == ord("m"):
                show_mask = not show_mask
                logger.info(f"Mask view: {'ENABLED' if show_mask else 'DISABLED'}")

        cv2.destroyWindow(self.tuning_window_name)
        # Note: We do NOT destroy the main window here to avoid focus flickers
        
        zones = {
            "in_zone": self.in_zone,
            "out_zone": self.out_zone
        }
        return self.config, zones
