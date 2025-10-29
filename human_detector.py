"""
Human Detector Module
Detects humans in frames using MediaPipe or OpenCV's face detection
"""
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Any

# Try to import MediaPipe for better detection
try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("MediaPipe not available. Using OpenCV Haar Cascades for detection.")


class HumanDetector:
    """
    Detects humans/faces in video frames.
    In Python, we use duck typing - no need to declare interfaces like in Java.
    """
    
    def __init__(self, use_mediapipe: bool = True):
        """
        Initialize the detector.
        
        Args:
            use_mediapipe: Whether to use MediaPipe (more accurate) or Haar Cascades
        """
        self.use_mediapipe = use_mediapipe and MEDIAPIPE_AVAILABLE
        self.detector: Any = None
        
        if self.use_mediapipe:
            # MediaPipe Face Detection - using the correct import
            try:
                # Try the older API first (more common)
                from mediapipe.python.solutions import face_detection as mp_face_detection
                self.detector = mp_face_detection.FaceDetection(
                    model_selection=1,  # 1 for full range (0-5m), 0 for short range (0-2m)
                    min_detection_confidence=0.5
                )
                self.use_old_api = True
            except (ImportError, AttributeError):
                # Fall back to OpenCV if MediaPipe structure is different
                print("MediaPipe face_detection not available. Falling back to OpenCV.")
                self.use_mediapipe = False
                self._init_opencv_detector()
        else:
            self._init_opencv_detector()
    
    def _init_opencv_detector(self) -> None:
        """Initialize OpenCV Haar Cascade detector."""
        # OpenCV Haar Cascade as fallback
        try:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'  # type: ignore
        except AttributeError:
            # If cv2.data doesn't exist, try direct path
            cascade_path = 'haarcascade_frontalface_default.xml'
        
        self.detector = cv2.CascadeClassifier(cascade_path)
        
        if self.detector.empty():
            raise RuntimeError("Failed to load Haar Cascade classifier")
    
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect humans/faces in the frame.
        
        Args:
            frame: BGR image from camera (numpy array)
            
        Returns:
            list: List of dictionaries containing detection info:
                  {'bbox': (x, y, w, h), 'distance_score': float}
                  distance_score: larger values = closer to camera
        """
        detections: List[Dict[str, Any]] = []
        
        if self.use_mediapipe:
            # MediaPipe expects RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.detector.process(rgb_frame)
            
            if hasattr(results, 'detections') and results.detections:
                h, w = frame.shape[:2]
                
                for detection in results.detections:
                    bbox = detection.location_data.relative_bounding_box
                    
                    # Convert normalized coordinates to pixel coordinates
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    width = int(bbox.width * w)
                    height = int(bbox.height * h)
                    
                    # Use bbox area as distance score (bigger = closer)
                    distance_score = width * height
                    
                    detections.append({
                        'bbox': (x, y, width, height),
                        'distance_score': distance_score
                    })
        else:
            # Haar Cascade detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            for (x, y, w, h) in faces:
                distance_score = w * h
                detections.append({
                    'bbox': (x, y, w, h),
                    'distance_score': distance_score
                })
        
        return detections
    
    def get_largest_detection(self, detections: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """
        Get the detection with the largest bounding box (closest person).
        
        Args:
            detections: List of detection dictionaries
            
        Returns:
            dict or None: Largest detection or None if no detections
        """
        if not detections:
            return None
        
        # Python's max with key parameter - similar to Java's Comparator
        return max(detections, key=lambda d: d['distance_score'])
    
    def cleanup(self) -> None:
        """Release detector resources."""
        if self.use_mediapipe and hasattr(self.detector, 'close'):
            self.detector.close()