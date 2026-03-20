import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Tuple

class TrackedBall:
    def __init__(self, object_id, centroid, area, trail_length):
        self.id = object_id
        self.centroid = centroid
        self.area = area
        self.history = deque([centroid], maxlen=trail_length)
        self.area_history = deque([area], maxlen=trail_length)
        self.velocity = (0.0, 0.0)
        self.disappeared = 0


class BallTracker:
    def __init__(self, max_distance=80, max_disappeared=10, trail_length=8):
        self.next_object_id = 0
        self.balls = {} # ID -> TrackedBall
        
        self.max_distance = max_distance
        self.max_disappeared = max_disappeared
        self.trail_length = trail_length

    def register(self, centroid, area):
        self.balls[self.next_object_id] = TrackedBall(
            self.next_object_id, centroid, area, self.trail_length
        )
        self.next_object_id += 1

    def deregister(self, object_id):
        if object_id in self.balls:
            del self.balls[object_id]

    def _get_predicted_centroid(self, object_id):
        ball = self.balls[object_id]
        return (ball.centroid[0] + ball.velocity[0], ball.centroid[1] + ball.velocity[1])


    def update(self, detections):
        """
        detections: list of (cx, cy, area)
        """
        if len(detections) == 0:
            for object_id in list(self.balls.keys()):
                self.balls[object_id].disappeared += 1
                if self.balls[object_id].disappeared > self.max_disappeared:
                    self.deregister(object_id)
            return {oid: ball.centroid for oid, ball in self.balls.items()}

        new_centroids = [(d[0], d[1]) for d in detections]

        if len(self.balls) == 0:
            for i in range(0, len(detections)):
                self.register(new_centroids[i], detections[i][2])
        else:
            object_ids = list(self.balls.keys())
            
            # Use predicted centroids for matching instead of current centroids
            predicted_centroids = [self._get_predicted_centroid(oid) for oid in object_ids]

            # Compute distances between predicted positions and new detections
            D = np.linalg.norm(np.array(predicted_centroids)[:, np.newaxis] - np.array(new_centroids), axis=2)

            # Match greedily based on minimum distance
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                
                if D[row, col] > self.max_distance:
                    continue

                object_id = object_ids[row]
                new_pos = new_centroids[col]
                ball = self.balls[object_id]
                old_pos = ball.centroid
                
                # Update Velocity (simple diff for now, could be smoothed)
                new_v = (new_pos[0] - old_pos[0], new_pos[1] - old_pos[1])
                # Exponential moving average for velocity
                alpha = 0.7
                old_v = ball.velocity
                ball.velocity = (
                    int(alpha * new_v[0] + (1 - alpha) * old_v[0]),
                    int(alpha * new_v[1] + (1 - alpha) * old_v[1])
                )

                ball.centroid = new_pos
                ball.area = detections[col][2]
                ball.area_history.append(detections[col][2])
                ball.history.append(new_pos)
                ball.disappeared = 0

                used_rows.add(row)
                used_cols.add(col)

            # Deregister objects not found
            unused_rows = set(range(0, D.shape[0])).difference(used_rows)
            for row in unused_rows:
                object_id = object_ids[row]
                ball = self.balls[object_id]
                ball.disappeared += 1
                
                # If disappeared, project forward using velocity!
                vx, vy = ball.velocity
                ball.centroid = (int(ball.centroid[0] + vx), int(ball.centroid[1] + vy))
                
                if ball.disappeared > self.max_disappeared:
                    self.deregister(object_id)

            # Register new centroids
            unused_cols = set(range(0, D.shape[1])).difference(used_cols)
            for col in unused_cols:
                self.register(new_centroids[col], detections[col][2])

        return {oid: ball.centroid for oid, ball in self.balls.items()}

    def get_history(self, object_id):
        ball = self.balls.get(object_id)
        return list(ball.history) if ball else []

    def get_area(self, object_id):
        ball = self.balls.get(object_id)
        return ball.area if ball else 0

    def get_velocity(self, object_id):
        ball = self.balls.get(object_id)
        return ball.velocity if ball else (0, 0)

