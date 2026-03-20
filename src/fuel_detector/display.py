import cv2

class Display:
    def __init__(self):
        self.show_debug = True

    def draw(self, frame, tracking_data, detections, in_count, out_count, 
            in_zone=None, out_zone=None, tracker=None):
        """
        frame: raw image
        tracking_data: dict of ID -> centroid
        detections: list of (cx, cy, radius)
        in_count, out_count: current tallies
        in_zone, out_zone: [x, y, w, h] or None
        tracker: optional tracker instance to get history
        """
        if frame is None:
            return None
            
        annotated = frame.copy()

        # 1. Draw ROIs
        if in_zone:
            x, y, w, h = in_zone
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(annotated, "IN", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if out_zone:
            x, y, w, h = out_zone
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(annotated, "OUT", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 2. Draw detections and tracks (if debug enabled)
        if self.show_debug:
            for (cx, cy, r, _) in detections:
                cv2.circle(annotated, (cx, cy), r, (0, 255, 255), 1)

            for object_id, centroid in tracking_data.items():
                cx, cy = centroid
                cv2.circle(annotated, (cx, cy), 4, (0, 165, 255), -1)

                if tracker:
                    # Draw ID and Area
                    area = tracker.get_area(object_id)
                    cv2.putText(annotated, f"ID {object_id} ({area})", (centroid[0] - 10, centroid[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
                    
                    # Draw history (trails)
                    history = tracker.get_history(object_id)
                    for i in range(1, len(history)):
                        cv2.line(annotated, history[i-1], history[i], (0, 165, 255), 2)

                    # Draw Velocity/Prediction
                    vx, vy = tracker.get_velocity(object_id)
                    if vx != 0 or vy != 0:
                        predicted = (int(centroid[0] + vx), int(centroid[1] + vy))
                        cv2.line(annotated, centroid, predicted, (255, 0, 0), 1)
                        cv2.circle(annotated, predicted, 2, (255, 0, 0), -1)
                else:
                    cv2.putText(annotated, f"ID {object_id}", (cx - 10, cy - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

        # 3. Draw Counters (Large overlay)
        overlay_color = (0, 0, 0)
        cv2.rectangle(annotated, (10, 10), (250, 100), overlay_color, -1)
        # Background opacity
        cv2.addWeighted(annotated, 0.7, annotated, 0.3, 0, annotated)
        
        cv2.putText(annotated, f"IN:  {in_count}", (30, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.putText(annotated, f"OUT: {out_count}", (30, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        return annotated
