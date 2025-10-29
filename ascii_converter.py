"""
ASCII Converter Module
Converts images to ASCII art with dynamic sizing
"""
import cv2
import numpy as np
from typing import Tuple, List


class ASCIIConverter:
    """
    Converts images to ASCII art representation.
    Python note: String handling is much simpler than Java's StringBuilder.
    """
    
    # ASCII characters from darkest to brightest
    # Different character sets for different detail levels
    ASCII_CHARS_DETAILED = "@%#*+=-:. "
    ASCII_CHARS_SIMPLE = "@#*. "
    
    def __init__(self, min_cols: int = 40, max_cols: int = 120, 
                 min_distance: int = 5000, max_distance: int = 50000):
        """
        Initialize ASCII converter with dynamic sizing parameters.
        
        Args:
            min_cols: Minimum ASCII columns (when far from camera)
            max_cols: Maximum ASCII columns (when close to camera)
            min_distance: Distance score considered "close"
            max_distance: Distance score considered "far"
        """
        self.min_cols = min_cols
        self.max_cols = max_cols
        self.min_distance = min_distance
        self.max_distance = max_distance
        
    def calculate_ascii_size(self, distance_score: float) -> int:
        """
        Calculate ASCII grid size based on distance.
        Closer = fewer, larger characters. Farther = more, smaller characters.
        
        Args:
            distance_score: Bounding box area (larger = closer)
            
        Returns:
            int: Number of columns for ASCII art
        """
        # Clamp distance score to valid range
        clamped_distance = max(self.min_distance, min(distance_score, self.max_distance))
        
        # Map distance to column count (inverse relationship)
        # Close (large distance_score) -> fewer columns (max_cols maps to min visual size)
        # Far (small distance_score) -> more columns (min_cols for max visual size)
        normalized = (clamped_distance - self.min_distance) / (self.max_distance - self.min_distance)
        
        # Invert: closer = fewer columns = bigger ASCII chars
        cols = int(self.max_cols - normalized * (self.max_cols - self.min_cols))
        
        return max(self.min_cols, min(cols, self.max_cols))
    
    def image_to_ascii(self, image: np.ndarray, cols: int = 80, use_detailed: bool = True) -> str:
        """
        Convert an image to ASCII art string.
        
        Args:
            image: Input image (BGR numpy array)
            cols: Number of ASCII columns
            use_detailed: Use detailed or simple character set
            
        Returns:
            str: ASCII art as multi-line string
        """
        # Select character set
        chars = self.ASCII_CHARS_DETAILED if use_detailed else self.ASCII_CHARS_SIMPLE
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate dimensions maintaining aspect ratio
        h, w = gray.shape
        cell_width = w / cols
        cell_height = cell_width * 2.2  # ASCII chars are taller than wide
        rows = int(h / cell_height)
        
        if rows == 0 or cols == 0:
            return ""
        
        # Resize image to match ASCII grid
        resized = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)
        
        # Ensure we have a proper 2D array for iteration
        if resized.ndim == 1:
            # Handle 1D array case
            resized = resized.reshape(1, -1)
        
        # Convert pixels to ASCII
        ascii_lines: List[str] = []
        for row_idx in range(resized.shape[0]):
            line = ""
            for col_idx in range(resized.shape[1]):
                pixel = resized[row_idx, col_idx]
                # Map pixel value (0-255) to character index
                char_index = int(pixel / 256 * len(chars))
                char_index = min(char_index, len(chars) - 1)
                line += chars[char_index]
            ascii_lines.append(line)
        
        # Python note: '\n'.join() is like Java's String.join()
        return '\n'.join(ascii_lines)
    
    def frame_to_ascii_with_distance(self, frame: np.ndarray, distance_score: float) -> Tuple[str, int]:
        """
        Convert frame to ASCII with automatic size adjustment based on distance.
        
        Args:
            frame: Input frame (BGR numpy array)
            distance_score: Distance metric from detector
            
        Returns:
            tuple: (ascii_string, cols_used)
        """
        cols = self.calculate_ascii_size(distance_score)
        ascii_art = self.image_to_ascii(frame, cols=cols, use_detailed=True)
        return ascii_art, cols
    
    def crop_to_bbox(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Crop frame to bounding box with padding.
        
        Args:
            frame: Input frame
            bbox: Tuple (x, y, w, h)
            
        Returns:
            numpy array: Cropped image
        """
        x, y, w, h = bbox
        h_frame, w_frame = frame.shape[:2]
        
        # Add 20% padding
        padding = 0.2
        pad_w = int(w * padding)
        pad_h = int(h * padding)
        
        # Ensure bounds are within frame
        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(w_frame, x + w + pad_w)
        y2 = min(h_frame, y + h + pad_h)
        
        return frame[y1:y2, x1:x2]