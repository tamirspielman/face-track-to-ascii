"""
Camera Controller Module
Handles camera access and frame capture
"""
import cv2
import numpy as np
from typing import Tuple, Optional


class CameraController:
    """
    Manages camera initialization and frame capture.
    Similar to Java's try-with-resources, but Python uses context managers or manual release.
    """
    
    def __init__(self, source: int = 0, width: int = 1280, height: int = 720):
        """
        Initialize camera controller.
        
        Args:
            source: Camera index (0 for default webcam)
            width: Desired frame width
            height: Desired frame height
        """
        self.source = source
        self.width = width
        self.height = height
        self.cap: Optional[cv2.VideoCapture] = None
        
    def open(self) -> None:
        """Open the camera and configure settings."""
        self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera source {self.source}")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        
        print(f"Camera opened: {self.width}x{self.height}")
        
    def read_frame(self) -> Tuple[bool, np.ndarray]:
        """
        Read a single frame from the camera.
        
        Returns:
            tuple: (success, frame) where success is bool and frame is numpy array
        """
        if self.cap is None:
            raise RuntimeError("Camera not opened. Call open() first.")
        
        return self.cap.read()
    
    def is_opened(self) -> bool:
        """Check if camera is currently opened."""
        return self.cap is not None and self.cap.isOpened()
    
    def release(self) -> None:
        """Release camera resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            print("Camera released")
    
    def __enter__(self) -> 'CameraController':
        """Context manager entry - allows 'with' statement usage."""
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """Context manager exit - automatic cleanup."""
        self.release()
        return False