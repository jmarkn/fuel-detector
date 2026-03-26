import cv2
import numpy as np
from loguru import logger


class MarkerAnchor:
    """
    Anchors zone bounding boxes to physical structures using AprilTag markers.
    
    During calibration, stores reference marker corners alongside zone coordinates.
    Each frame, detects markers, computes a homography from reference -> current,
    and transforms the zone coordinates to follow camera motion.
    """

    # Map config string -> cv2 constant
    DICT_MAP = {
        "DICT_APRILTAG_36h11": cv2.aruco.DICT_APRILTAG_36h11,
        "DICT_APRILTAG_36h10": cv2.aruco.DICT_APRILTAG_36h10,
        "DICT_APRILTAG_25h9": cv2.aruco.DICT_APRILTAG_25h9,
        "DICT_APRILTAG_16h5": cv2.aruco.DICT_APRILTAG_16h5,
        "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
        "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
        "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
    }

    def __init__(self, config):
        dict_name = config.get("aruco_dictionary", "DICT_APRILTAG_36h11")
        dict_id = self.DICT_MAP.get(dict_name, cv2.aruco.DICT_APRILTAG_36h11)
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)

        self.min_markers = config.get("anchor_min_markers", 1)
        self.enabled = config.get("anchor_enabled", True)

        # Grace period: how many frames to keep using last-known zones when markers vanish
        self.grace_frames = config.get("anchor_grace_frames", 15)
        self._frames_since_seen = 0

        # Smoothing: rolling average over recent zone positions
        self.smooth_window = config.get("anchor_smooth_window", 5)
        self._in_zone_history = []   # list of [x, y, w, h]
        self._out_zone_history = []  # list of [x, y, w, h]

        # Reference state (set during calibration)
        self.ref_corners = {}   # marker_id -> 4x2 corner array
        self.ref_in_zone = None # [x, y, w, h]
        self.ref_out_zone = None

        # Last known good zones (used during grace period)
        self._last_in_zone = None
        self._last_out_zone = None

        self._zones_visible = False
        self._has_reference = False

    def _detect_markers(self, frame):
        """Detect AprilTag markers and return {id: corners_4x2} dict."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners_list, ids, _ = self.detector.detectMarkers(gray)

        result = {}
        if ids is not None:
            for i, marker_id in enumerate(ids.flatten()):
                result[int(marker_id)] = corners_list[i][0]  # shape (4, 2)
        return result

    def set_reference(self, frame, zones):
        """
        Capture the reference marker positions from the calibration frame.
        
        frame: the frame used during calibration
        zones: dict with 'in_zone' and 'out_zone' keys, each [x, y, w, h] or None
        """
        self.ref_corners = self._detect_markers(frame)
        self.ref_in_zone = zones.get("in_zone")
        self.ref_out_zone = zones.get("out_zone")

        # Reset smoothing and grace state
        self._in_zone_history.clear()
        self._out_zone_history.clear()
        self._last_in_zone = self.ref_in_zone
        self._last_out_zone = self.ref_out_zone
        self._frames_since_seen = 0
        self._has_reference = True

        if not self.ref_corners:
            logger.warning("No AprilTag markers detected in reference frame. "
                           "Anchor tracking will not work until markers are visible.")
        else:
            logger.info(f"Anchor reference set with {len(self.ref_corners)} marker(s): "
                        f"IDs {list(self.ref_corners.keys())}")

        self._zones_visible = bool(self.ref_corners)

    def _build_point_pairs(self, current_corners):
        """
        Match reference and current marker corners by ID.
        Returns (ref_points, cur_points) as Nx2 arrays, or (None, None) if insufficient.
        """
        ref_pts = []
        cur_pts = []
        for marker_id, ref_c in self.ref_corners.items():
            if marker_id in current_corners:
                ref_pts.append(ref_c)     # 4x2
                cur_pts.append(current_corners[marker_id])  # 4x2

        if len(ref_pts) < self.min_markers:
            return None, None

        ref_pts = np.vstack(ref_pts).astype(np.float64)   # Nx2
        cur_pts = np.vstack(cur_pts).astype(np.float64)    # Nx2
        return ref_pts, cur_pts

    def _transform_zone(self, zone, H):
        """
        Transform a zone [x, y, w, h] using homography H.
        Returns [x, y, w, h] of the bounding rect of the transformed corners,
        or None if the transformed zone falls outside reasonable bounds.
        """
        if zone is None or H is None:
            return None

        x, y, w, h = zone
        corners = np.array([
            [x, y],
            [x + w, y],
            [x + w, y + h],
            [x, y + h]
        ], dtype=np.float64).reshape(-1, 1, 2)

        transformed = cv2.perspectiveTransform(corners, H)
        transformed = transformed.reshape(-1, 2)

        # Compute axis-aligned bounding rect
        x_min = int(np.round(transformed[:, 0].min()))
        y_min = int(np.round(transformed[:, 1].min()))
        x_max = int(np.round(transformed[:, 0].max()))
        y_max = int(np.round(transformed[:, 1].max()))

        return [x_min, y_min, x_max - x_min, y_max - y_min]

    def _smooth_zone(self, zone, history):
        """
        Add zone to history and return the rolling average.
        Returns smoothed [x, y, w, h] or None.
        """
        if zone is None:
            return None

        history.append(zone)
        if len(history) > self.smooth_window:
            history.pop(0)

        avg = [0.0, 0.0, 0.0, 0.0]
        for z in history:
            for i in range(4):
                avg[i] += z[i]
        n = len(history)
        return [int(round(avg[i] / n)) for i in range(4)]

    def transform_zones(self, frame):
        """
        Detect markers in the current frame, compute homography from reference,
        and return transformed zones.
        
        Returns:
            (in_zone, out_zone) - each is [x, y, w, h] or None if not visible
            Also sets self.zones_visible for external queries.
        """
        if not self.enabled or not self.ref_corners:
            # No reference set or anchoring disabled — return original zones
            self._zones_visible = True
            return self.ref_in_zone, self.ref_out_zone

        current_corners = self._detect_markers(frame)
        ref_pts, cur_pts = self._build_point_pairs(current_corners)

        if ref_pts is None:
            # No markers matched — use grace period
            self._frames_since_seen += 1
            if self._frames_since_seen <= self.grace_frames:
                # Use last known zones during grace period
                self._zones_visible = True
                return self._last_in_zone, self._last_out_zone
            else:
                self._zones_visible = False
                return None, None

        # Markers found — reset grace counter
        self._frames_since_seen = 0

        # Need at least 4 point pairs for homography (1 marker = 4 corners)
        if len(ref_pts) >= 4:
            H, mask = cv2.findHomography(ref_pts, cur_pts, cv2.RANSAC, 5.0)
        else:
            # Fallback: affine transform if we somehow have < 4 points
            # (shouldn't happen with min_markers=1 since each marker has 4 corners)
            H, _ = cv2.estimateAffine2D(ref_pts, cur_pts)
            if H is not None:
                H = np.vstack([H, [0, 0, 1]])

        if H is None:
            # Homography failed — treat as missed frame, use grace period
            self._frames_since_seen += 1
            if self._frames_since_seen <= self.grace_frames:
                self._zones_visible = True
                return self._last_in_zone, self._last_out_zone
            else:
                self._zones_visible = False
                return None, None

        raw_in = self._transform_zone(self.ref_in_zone, H)
        raw_out = self._transform_zone(self.ref_out_zone, H)

        # Smooth zone positions with rolling average
        in_zone = self._smooth_zone(raw_in, self._in_zone_history)
        out_zone = self._smooth_zone(raw_out, self._out_zone_history)

        # Cache as last known good
        if in_zone is not None:
            self._last_in_zone = in_zone
        if out_zone is not None:
            self._last_out_zone = out_zone

        self._zones_visible = (in_zone is not None or out_zone is not None)
        return in_zone, out_zone

    @property
    def zones_visible(self):
        return self._zones_visible

    @property
    def has_reference(self):
        """True if set_reference has been called (even if markers weren't found)."""
        return self._has_reference
