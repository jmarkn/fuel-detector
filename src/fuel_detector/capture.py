import cv2
from loguru import logger

class VideoCapture:
    def __init__(self, source):
        """
        Initialize capture from camera index or video file.
        source: int (camera index) or str (file path)
        """
        # Try to convert source to int if it's a string representing an integer (camera index)
        try:
            self.source = int(source)
        except (ValueError, TypeError):
            self.source = source
            
        self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            logger.error(f"Failed to open video source: {self.source}")
        else:
            logger.success(f"Initialized capture from: {self.source}")

    def get_frame(self):
        """Returns (success, frame)"""
        if self.cap is None:
            return False, None
        return self.cap.read()

    def release(self):
        if self.cap:
            self.cap.release()
            logger.info("Video capture released")

    @property
    def fps(self):
        return self.cap.get(cv2.CAP_PROP_FPS) if self.cap else 0

    @property
    def width(self):
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if self.cap else 0

    @property
    def height(self):
        return int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if self.cap else 0
