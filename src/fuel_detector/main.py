import typer
import cv2
import json
import os
from loguru import logger
from fuel_detector.capture import VideoCapture
from fuel_detector.detector import BallDetector
from fuel_detector.tracker import BallTracker
from fuel_detector.counter import BallCounter
from fuel_detector.display import Display
from fuel_detector.gui import ConfigGUI
from fuel_detector.anchor import MarkerAnchor

app = typer.Typer()

def load_json(path):
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None

def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

class FuelCounterApp:
    def __init__(self, source, config_path, zones_path, debug, record, record_dir):
        self.source = source
        self.config_path = config_path
        self.zones_path = zones_path
        self.debug = debug
        self.record = record
        self.record_dir = record_dir
        
        self.config = load_json(self.config_path) or {}
        self.zones = load_json(self.zones_path) or {}
        
        self.cap = VideoCapture(self.source)
        self.detector = BallDetector(self.config, debug=self.debug)
        self.tracker = BallTracker(
            max_distance=self.config.get("tracker_max_distance", 80),
            max_disappeared=self.config.get("tracker_max_missing_frames", 10),
            trail_length=self.config.get("trail_length", 8)
        )
        self.counter = BallCounter(
            in_zone=self.zones.get("in_zone"),
            out_zone=self.zones.get("out_zone"),
            debounce_frames=self.config.get("debounce_frames", 5),
            min_frames_in_zone=self.config.get("min_frames_in_zone", 3)
        )
        
        self.renderer = Display()
        self.renderer.show_debug = self.debug
        self.WINDOW_NAME = "FRC Ball Counter"
        self.gui = ConfigGUI(self.config, window_name=self.WINDOW_NAME, detector=self.detector)
        self.anchor = MarkerAnchor(self.config)
        
        # State tracking
        self.frame_count = 0
        self.video_ended = False
        self.paused = False
        self.advance_frame = False
        self.tuning_active = False
        self.show_mask = False
        
        self.video_writer = None
        self.first_frame_used = False
        self.new_frame_acquired = False
        self.current_frame = None
        
        # Output artifacts
        self.detections = []
        self.tracking_data = {}
        self.mask = None
        self.in_c = 0
        self.out_c = 0

    def setup_recording(self):
        from datetime import datetime
        if not self.record:
            return
            
        os.makedirs(self.record_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        record_path = os.path.join(self.record_dir, f"fuel_{timestamp}.mp4")
        
        ret, probe_frame = self.cap.get_frame()
        if ret and probe_frame is not None:
            h, w = probe_frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = self.config.get("fps_target", 30)
            self.video_writer = cv2.VideoWriter(record_path, fourcc, fps, (w, h))
            logger.info(f"Recording raw video to: {record_path}")
            self.current_frame = probe_frame
            self.first_frame_used = True
            self.frame_count = 1
            self.new_frame_acquired = True
        else:
            logger.error("Failed to acquire frame for recording setup.")

    def handle_keyboard_events(self, key):
        if key == ord("q"):
            return False
        elif key == ord(" "):
            self.paused = not self.paused
            logger.info(f"Playback {'paused' if self.paused else 'resumed'}")
        elif key == ord(".") and self.paused:
            self.advance_frame = True
        elif key == ord("m"):
            self.show_mask = not self.show_mask
            logger.info(f"Mask view: {'ENABLED' if self.show_mask else 'DISABLED'}")
        elif key == ord("t"):
            self.tuning_active = not self.tuning_active
            if self.tuning_active:
                self.gui.create_tuning_window()
                logger.info("Live tuning enabled.")
            else:
                cv2.destroyWindow(self.gui.tuning_window_name)
                save_json(self.config_path, self.config)
                logger.info("Live tuning disabled. Config saved.")
        elif key == ord("r"):
            if self.current_frame is not None:
                logger.info("Entering calibration mode on current frame.")
                new_config, new_zones = self.gui.run_calibration(self.current_frame)
                if new_zones:
                    self.zones = new_zones
                    self.config = new_config
                    self.counter.update_zones(self.zones["in_zone"], self.zones["out_zone"])
                    self.anchor.set_reference(self.current_frame, self.zones)
                    save_json(self.zones_path, self.zones)
                    save_json(self.config_path, self.config)
                    self.detector.config = self.config
                    logger.success("Zones and Config saved.")
            else:
                logger.warning("No frame available to calibrate.")
        elif key == ord("c"):
            self.counter.reset()
            self.in_c, self.out_c = 0, 0
            logger.info("Counts reset to zero.")
        elif key == ord("d"):
            self.renderer.show_debug = not self.renderer.show_debug
            logger.info(f"Debug overlay: {self.renderer.show_debug}")
        return True

    def acquire_next_frame(self):
        if not self.first_frame_used:
            self.new_frame_acquired = False
            if not self.video_ended and (not self.paused or self.advance_frame):
                ret, frame = self.cap.get_frame()
                if not ret or frame is None:
                    if not str(self.source).isdigit():
                        if not self.video_ended:
                            logger.info("End of video file reached. Press 'q' to exit.")
                        self.video_ended = True
                    else:
                        return False # camera died
                else:
                    self.frame_count += 1
                    self.advance_frame = False
                    self.new_frame_acquired = True
                    self.current_frame = frame
        else:
            self.first_frame_used = False

        if self.new_frame_acquired and self.video_writer is not None:
            self.video_writer.write(self.current_frame)
            
        return True
        
    def check_calibration(self):
        if self.zones.get("in_zone") is None or self.zones.get("out_zone") is None:
            logger.warning("Zones not configured. Entering calibration mode.")
            new_config, new_zones = self.gui.run_calibration(self.current_frame)
            if new_zones:
                self.zones = new_zones
                self.config = new_config
                self.counter.update_zones(self.zones["in_zone"], self.zones["out_zone"])
                self.anchor.set_reference(self.current_frame, self.zones)
                save_json(self.zones_path, self.zones)
                save_json(self.config_path, self.config)
                self.detector.config = self.config
                logger.success("Zones and Config saved.")
                return True
            else:
                logger.error("Initial calibration canceled. Exiting.")
                return False
        elif not self.anchor.has_reference:
            # Zones loaded from config but anchor not yet initialized — set reference on first frame
            self.anchor.set_reference(self.current_frame, self.zones)
        return True

    def process_video(self):
        logger.info("Entering main loop. Press 'q' to quit, 'r' to re-calibrate, 'c' to reset counts.")
        logger.info("Replay Controls: 'space' to pause/resume, '.' to advance frame when paused.")
        logger.info("Tuning: 't' to toggle live HSV sliders.")

        self.setup_recording()
        
        try:
            while True:
                if self.tuning_active:
                    self.gui.update_config_from_trackbars()

                if not self.acquire_next_frame():
                    if not self.video_ended: 
                        break # camera stream died

                if self.new_frame_acquired:
                    if not self.check_calibration():
                        break

                    # Transform zones to follow camera motion via AprilTag anchoring
                    anchored_in, anchored_out = self.anchor.transform_zones(self.current_frame)
                    if self.anchor.zones_visible:
                        self.counter.update_zones(anchored_in, anchored_out)
                    else:
                        self.counter.update_zones(None, None)
                        self.counter.clear_residency()

                    active_zones = {"in_zone": self.counter.in_zone, "out_zone": self.counter.out_zone}
                    self.detections, self.mask = self.detector.detect(self.current_frame, return_mask=True, zones=active_zones)
                    tracker_inputs = [(d[0], d[1], d[3]) for d in self.detections]
                    self.tracking_data = self.tracker.update(tracker_inputs)
                    self.in_c, self.out_c = self.counter.process(self.tracking_data, self.tracker, self.frame_count)
                elif self.current_frame is not None and self.tuning_active:
                    # Re-run detection only when tuning HSV sliders while paused
                    prev_debug = self.detector.debug
                    self.detector.debug = False
                    self.detections, self.mask = self.detector.detect(self.current_frame, return_mask=True)
                    self.detector.debug = prev_debug

                if self.current_frame is not None:
                    display_src = cv2.cvtColor(self.mask, cv2.COLOR_GRAY2BGR) if self.show_mask else self.current_frame
                    
                    annotated_frame = self.renderer.draw(
                        display_src, self.tracking_data, self.detections, 
                        self.in_c, self.out_c, self.counter.in_zone, self.counter.out_zone, 
                        tracker=self.tracker
                    )
                    
                    if self.paused:
                        cv2.putText(annotated_frame, "PAUSED", (annotated_frame.shape[1] - 150, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    if self.tuning_active:
                        cv2.putText(annotated_frame, "TUNING MODE", (annotated_frame.shape[1] - 250, 90),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    if self.show_mask:
                        cv2.putText(annotated_frame, "MASK VIEW", (annotated_frame.shape[1] - 200, 130),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
                    if not self.anchor.zones_visible:
                        cv2.putText(annotated_frame, "NO ANCHOR", (annotated_frame.shape[1] - 220, 170),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                    cv2.imshow(self.WINDOW_NAME, annotated_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if not self.handle_keyboard_events(key):
                    break

        finally:
            self.cap.release()
            if self.video_writer is not None:
                self.video_writer.release()
                logger.info("Recording saved and closed.")
            cv2.destroyAllWindows()
            logger.info("Application shut down cleanly")

@app.command()
def run(
    source: str = typer.Option("0", help="Camera index or path to video file"),
    config_path: str = typer.Option("config/config.json", help="Path to config file"),
    zones_path: str = typer.Option("config/zones.json", help="Path to zones file"),
    debug: bool = typer.Option(True, help="Enable debug overlay"),
    record: bool = typer.Option(False, help="Record raw video feed"),
    record_dir: str = typer.Option("recordings", help="Directory to save recordings")
):
    """
    FRC Ball Counter - Phase 4 Clean Up
    """
    app_controller = FuelCounterApp(source, config_path, zones_path, debug, record, record_dir)
    app_controller.process_video()

if __name__ == "__main__":
    app()

