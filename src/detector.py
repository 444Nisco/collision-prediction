from ultralytics import YOLO


class Detector:
    def __init__(self):
        # Load YOLO once
        self.model = YOLO("yolo11n.pt")

    def track(self, frame):
        """
        Run YOLO detection + ByteTrack tracking
        on a single frame.
        """

        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )

        return results[0]