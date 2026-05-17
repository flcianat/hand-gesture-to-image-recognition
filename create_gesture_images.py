#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script to generate placeholder gesture images for testing
Run this once to create sample images in the gesture_images folder
"""

import cv2 as cv
import numpy as np
from pathlib import Path

def create_placeholder_images():
    """Create placeholder images for all gestures"""
    gesture_dir = Path('gesture_images')
    gesture_dir.mkdir(exist_ok=True)
    
    gestures = {
        'Open': (50, 200, 50),      # Green
        'Close': (50, 50, 200),     # Red
        'Pointer': (200, 150, 50),  # Blue
        'Thumbs_Up': (200, 50, 150)        # Magenta
    }
    
    for gesture_name, color in gestures.items():
        img = np.zeros((300, 400, 3), dtype=np.uint8)
        img[:] = color
        
        # Add gesture name in white text
        cv.putText(img, gesture_name, (60, 140),
                   cv.FONT_HERSHEY_SIMPLEX, 2.5, (255, 255, 255), 3)
        cv.putText(img, "(Gesture Image)", (80, 230),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 1)
        
        output_path = gesture_dir / f"{gesture_name}.png"
        cv.imwrite(str(output_path), img)
        print(f"Created: {output_path}")
    
    print(f"\nDone! Created placeholder images in '{gesture_dir}' folder")
    print("You can now run: python app.py")

if __name__ == '__main__':
    create_placeholder_images()
