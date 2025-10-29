"""
Main Application
Integrates camera, detection, and ASCII conversion
"""
import cv2
import argparse
import sys
import numpy as np
from typing import Optional, Dict, Any, Tuple
from camera_controller import CameraController
from human_detector import HumanDetector
from ascii_converter import ASCIIConverter
from ascii_display import ASCIIDisplay


class ASCIICameraApp:
    """
    Main application class that orchestrates all components.
    """
    
    def __init__(self, camera_source: int = 0, width: int = 1280, height: int = 720):
        """Initialize the application components."""
        self.camera = CameraController(source=camera_source, width=width, height=height)
        self.detector = HumanDetector(use_mediapipe=True)
        # INCREASED min_cols and max_cols for SMALLER characters
        self.ascii_converter = ASCIIConverter(
            min_cols=60,    # Increased from 30
            max_cols=150,   # Increased from 100
            min_distance=3000,
            max_distance=80000
        )
        self.ascii_display = ASCIIDisplay()
        self.running = False
        
    def run(self) -> None:
        """Main application loop."""
        try:
            # Open camera
            self.camera.open()
            self.running = True
            
            print("\n" + "="*60)
            print("ASCII Camera - Human Tracker")
            print("="*60)
            print("Instructions:")
            print("  - Move closer to camera: ASCII gets BIGGER (fewer, larger chars)")
            print("  - Move farther from camera: ASCII gets SMALLER (more, smaller chars)")
            print("  - Press 'q' or ESC to quit")
            print("  - Press 's' to save current ASCII art to file")
            print("  - Press '1' for original view")
            print("  - Press '2' for ASCII overlay view")
            print("  - Press '3' for side-by-side view")
            print("  - Press '4' for FULLSCREEN ASCII view")
            print("="*60 + "\n")
            
            frame_count = 0
            current_ascii = ""
            display_mode = 4  # 1=original, 2=ASCII overlay, 3=side-by-side, 4=fullscreen ASCII
            
            while self.running:
                # Read frame from camera
                success, frame = self.camera.read_frame()
                
                if not success:
                    print("Failed to read frame")
                    break
                
                frame_count += 1
                display_frame = frame.copy()
                
                # Detect humans in frame
                detections = self.detector.detect(frame)
                
                # Process the largest (closest) detection
                if detections:
                    largest = self.detector.get_largest_detection(detections)
                    
                    # Type guard to ensure largest is not None
                    if largest is not None:
                        bbox = largest['bbox']
                        distance_score = largest['distance_score']
                        
                        # Convert entire frame to ASCII with dynamic sizing
                        ascii_art, cols_used = self.ascii_converter.frame_to_ascii_with_distance(
                            frame, distance_score  # Use entire frame instead of cropped
                        )
                        
                        current_ascii = ascii_art
                        
                        # Create display frame based on current mode
                        if display_mode == 1:
                            # Original view with bounding box
                            x, y, w, h = bbox
                            cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                            info_text = f"Mode: Original | Cols: {cols_used} | Score: {distance_score:.0f} | Frame: {frame_count}"
                            display_frame = self.ascii_display.add_info_text(display_frame, info_text)
                            
                        elif display_mode == 2:
                            # ASCII overlay view
                            display_frame = self.ascii_display.create_ascii_overlay_frame(frame, ascii_art, bbox)
                            info_text = f"Mode: Overlay | Cols: {cols_used} | Score: {distance_score:.0f} | Frame: {frame_count}"
                            display_frame = self.ascii_display.add_info_text(display_frame, info_text)
                            
                        elif display_mode == 3:
                            # Side-by-side view
                            display_frame = self.ascii_display.create_side_by_side_frame(frame, ascii_art, bbox)
                            info_text = f"Mode: Side-by-Side | Cols: {cols_used} | Score: {distance_score:.0f} | Frame: {frame_count}"
                            # For side-by-side, put text at the top of the combined frame
                            cv2.putText(display_frame, info_text, (10, 30), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                            
                        elif display_mode == 4:
                            # FULLSCREEN ASCII view
                            display_frame = self.ascii_display.create_fullscreen_ascii_frame(frame, ascii_art)
                            info_text = f"Mode: Fullscreen ASCII | Cols: {cols_used} | Score: {distance_score:.0f} | Frame: {frame_count}"
                            display_frame = self.ascii_display.add_info_text(display_frame, info_text)
                        
                else:
                    # No detection
                    if display_mode == 4:
                        # For fullscreen mode, still convert the entire frame to ASCII
                        # Use MORE columns (120) for smaller characters when no detection
                        ascii_art, cols_used = self.ascii_converter.image_to_ascii(frame, cols=120)
                        current_ascii = ascii_art
                        display_frame = self.ascii_display.create_fullscreen_ascii_frame(frame, ascii_art)
                        info_text = f"Mode: Fullscreen ASCII | Cols: {cols_used} | No detection | Frame: {frame_count}"
                    else:
                        info_text = f"Mode: {display_mode} | No detection | Frame: {frame_count}"
                        cv2.putText(display_frame, "Please position yourself in front of the camera", 
                                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    display_frame = self.ascii_display.add_info_text(display_frame, info_text)
                
                # Show the frame
                cv2.imshow('ASCII Camera', display_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord('q'):  # ESC or 'q'
                    print("\nExiting...")
                    self.running = False
                elif key == ord('s'):  # Save ASCII art
                    if current_ascii:
                        self.save_ascii_art(current_ascii)
                    else:
                        print("No ASCII art to save!")
                elif key == ord('1'):  # Original view
                    display_mode = 1
                    print("Switched to Original view")
                elif key == ord('2'):  # ASCII overlay view
                    display_mode = 2
                    print("Switched to ASCII Overlay view")
                elif key == ord('3'):  # Side-by-side view
                    display_mode = 3
                    print("Switched to Side-by-Side view")
                elif key == ord('4'):  # Fullscreen ASCII view
                    display_mode = 4
                    print("Switched to Fullscreen ASCII view")
                        
        except KeyboardInterrupt:
            print("\n\nInterrupted by user")
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.cleanup()
    
    def save_ascii_art(self, ascii_art: str) -> None:
        """Save ASCII art to a text file."""
        filename = f"ascii_art_{int(cv2.getTickCount())}.txt"
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(ascii_art)
            print(f"\nASCII art saved to: {filename}")
        except Exception as e:
            print(f"\nFailed to save: {e}")
    
    def cleanup(self) -> None:
        """Clean up resources."""
        self.running = False
        self.camera.release()
        self.detector.cleanup()
        cv2.destroyAllWindows()
        print("Cleanup complete")


def main() -> None:
    """
    Entry point for the application.
    """
    parser = argparse.ArgumentParser(
        description='ASCII Camera - Converts live video to ASCII art',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Use default camera
  python main.py --source 1         # Use second camera
  python main.py --width 640 --height 480  # Lower resolution
        """
    )
    
    parser.add_argument('--source', type=int, default=0,
                       help='Camera source index (default: 0)')
    parser.add_argument('--width', type=int, default=1280,
                       help='Camera width (default: 1280)')
    parser.add_argument('--height', type=int, default=720,
                       help='Camera height (default: 720)')
    
    args = parser.parse_args()
    
    # Create and run application
    app = ASCIICameraApp(
        camera_source=args.source,
        width=args.width,
        height=args.height
    )
    
    app.run()

if __name__ == '__main__':
    main()