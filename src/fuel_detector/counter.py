from loguru import logger

class BallCounter:
    def __init__(self, in_zone=None, out_zone=None, debounce_frames=5, min_frames_in_zone=3):
        """
        in_zone, out_zone: [x, y, w, h] or None
        """
        self.in_zone = in_zone
        self.out_zone = out_zone
        self.in_count = 0
        self.out_count = 0
        
        self.debounce_frames = debounce_frames
        self.min_frames_in_zone = min_frames_in_zone
        self.counted_ids = {} # ID -> timestamp/frame_count
        
        # ID -> frames_spent_inside
        self.in_zone_residency = {} 
        self.out_zone_residency = {}

    def is_in_rect(self, point, rect):
        if rect is None:
            return False
        x, y, w, h = rect
        px, py = point
        return x <= px <= x + w and y <= py <= y + h

    def _process_zone(self, object_id, centroid, zone_rect, residency_dict, label, tracker, frame_count):
        """Helper to handle detection/exit logic for a specific zone."""
        if self.is_in_rect(centroid, zone_rect):
            residency_dict[object_id] = residency_dict.get(object_id, 0) + 1
        elif object_id in residency_dict:
            residency = residency_dict[object_id]
            if residency >= self.min_frames_in_zone:
                # Check direction (moving downwards)
                history = tracker.get_history(object_id)
                if len(history) >= 2 and centroid[1] > history[-2][1]:
                    self.counted_ids[object_id] = frame_count
                    if label == "IN":
                        self.in_count += 1
                        total = self.in_count
                    else:
                        self.out_count += 1
                        total = self.out_count
                    
                    area = tracker.get_area(object_id)
                    logger.success(f"Ball {object_id} EXITED {label} zone. Total: {total} (Area: {area}, Resident: {residency} frames)")
            else:
                logger.debug(f"Ball {object_id} exited {label} zone too quickly ({residency} frames). Skipping count.")
            
            del residency_dict[object_id]

    def process(self, tracking_data, tracker, frame_count):
        """
        tracking_data: dict of ID -> current centroid
        tracker: BallTracker instance to access history
        """
        active_ids = set(tracking_data.keys())

        for object_id, centroid in tracking_data.items():
            # Skip if already counted recently (debounce)
            if object_id in self.counted_ids:
                if frame_count - self.counted_ids[object_id] < self.debounce_frames:
                    continue

            # Process both zones using helper
            self._process_zone(object_id, centroid, self.in_zone, self.in_zone_residency, "IN", tracker, frame_count)
            self._process_zone(object_id, centroid, self.out_zone, self.out_zone_residency, "OUT", tracker, frame_count)

        # Cleanup: Remove IDs that are no longer being tracked
        for residency in [self.in_zone_residency, self.out_zone_residency]:
            for oid in list(residency.keys()):
                if oid not in active_ids:
                    del residency[oid]

        return self.in_count, self.out_count
    
    def update_zones(self, in_zone, out_zone):
        self.in_zone = in_zone
        self.out_zone = out_zone

    def clear_residency(self):
        self.in_zone_residency.clear()
        self.out_zone_residency.clear()

    def reset(self):
        self.in_count = 0
        self.out_count = 0
        self.counted_ids = {}
