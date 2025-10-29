"""
ASCII Display Module
Handles displaying ASCII art on OpenCV frames
"""
import cv2
import numpy as np
from typing import Tuple, List


class ASCIIDisplay:
    """
    Handles rendering ASCII art on OpenCV frames
    """
    
    def __init__(self):
        pass
    
    def create_fullscreen_ascii_frame(self, frame: np.ndarray, ascii_art: str) -> np.ndarray:
        """
        Create a frame where ASCII art covers the entire screen.
        
        Args:
            frame: Original camera frame (for dimensions)
            ascii_art: ASCII art string
            
        Returns:
            Frame with fullscreen ASCII art
        """
        # Get frame dimensions
        h, w = frame.shape[:2]
        
        # Create a black background
        ascii_frame = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Split ASCII art into lines
        ascii_lines = ascii_art.split('\n')
        ascii_rows = len(ascii_lines)
        ascii_cols = len(ascii_lines[0]) if ascii_lines else 0
        
        if ascii_rows == 0 or ascii_cols == 0:
            return ascii_frame
        
        # Calculate font properties to fill the screen - SMALLER FONT
        font_scale = min(w / (ascii_cols * 15), h / (ascii_rows * 30))  # Increased divisors for smaller font
        font_scale = max(0.05, min(font_scale, 0.8))  # Smaller minimum and maximum
        thickness = max(1, int(font_scale * 1.5))  # Thinner lines
        
        # Calculate starting position to center the ASCII art
        total_text_width = ascii_cols * int(w / ascii_cols)
        total_text_height = ascii_rows * int(h / ascii_rows)
        
        start_x = (w - total_text_width) // 2
        start_y = (h - total_text_height) // 2
        
        # Draw each character
        for row_idx, line in enumerate(ascii_lines):
            for col_idx, char in enumerate(line):
                char_x = start_x + int(col_idx * w / ascii_cols)
                char_y = start_y + int((row_idx + 1) * h / ascii_rows)
                
                cv2.putText(ascii_frame, char, (char_x, char_y),
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                           (255, 255, 255), thickness, cv2.LINE_AA)
        
        return ascii_frame
    
    def create_ascii_overlay_frame(self, frame: np.ndarray, ascii_art: str, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Create a frame where ASCII art replaces the detected region.
        
        Args:
            frame: Original camera frame
            ascii_art: ASCII art string
            bbox: Bounding box of the detection
            
        Returns:
            Frame with ASCII art overlay in the detection region
        """
        result_frame = frame.copy()
        x, y, w, h = bbox
        
        # Create a black rectangle for the ASCII background
        cv2.rectangle(result_frame, (x, y), (x + w, y + h), (0, 0, 0), -1)
        
        # Split ASCII art into lines
        ascii_lines = ascii_art.split('\n')
        ascii_rows = len(ascii_lines)
        ascii_cols = len(ascii_lines[0]) if ascii_lines else 0
        
        if ascii_rows == 0 or ascii_cols == 0:
            return result_frame
        
        # Calculate font properties - SMALLER FONT
        font_scale = min(w / (ascii_cols * 18), h / (ascii_rows * 35))  # Increased divisors
        font_scale = max(0.05, min(font_scale, 0.6))  # Smaller font
        thickness = max(1, int(font_scale * 1.5))  # Thinner lines
        
        # Draw each character
        for row_idx, line in enumerate(ascii_lines):
            for col_idx, char in enumerate(line):
                char_x = x + int(col_idx * w / ascii_cols)
                char_y = y + int((row_idx + 1) * h / ascii_rows)
                
                cv2.putText(result_frame, char, (char_x, char_y),
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                           (255, 255, 255), thickness, cv2.LINE_AA)
        
        return result_frame
    
    def create_side_by_side_frame(self, frame: np.ndarray, ascii_art: str, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Create a side-by-side view with original frame and ASCII art.
        
        Args:
            frame: Original camera frame
            ascii_art: ASCII art string
            bbox: Bounding box of the detection
            
        Returns:
            Combined frame with original and ASCII view
        """
        # Create frame with bounding box
        frame_with_bbox = frame.copy()
        x, y, w, h = bbox
        cv2.rectangle(frame_with_bbox, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Create ASCII overlay frame
        ascii_frame = self.create_ascii_overlay_frame(frame, ascii_art, bbox)
        
        # Resize frames to have same height for side-by-side
        h1, w1 = frame_with_bbox.shape[:2]
        h2, w2 = ascii_frame.shape[:2]
        
        # Use the original frame height
        target_height = h1
        frame1_resized = cv2.resize(frame_with_bbox, (int(w1 * target_height / h1), target_height))
        frame2_resized = cv2.resize(ascii_frame, (int(w2 * target_height / h2), target_height))
        
        # Combine horizontally
        combined = np.hstack((frame1_resized, frame2_resized))
        
        return combined
    
    def add_info_text(self, frame: np.ndarray, text: str, position: Tuple[int, int] = (10, 30)) -> np.ndarray:
        """
        Add information text to a frame.
        
        Args:
            frame: Input frame
            text: Text to display
            position: (x, y) position for the text
            
        Returns:
            Frame with added text
        """
        result_frame = frame.copy()
        cv2.putText(result_frame, text, position, 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return result_frame