"""
Dual Camera UAV Triangulation System
Enables 3D position tracking of UAVs using two cameras with different zoom levels (2x and 20x)
Cameras positioned less than 1 meter apart
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional
import json

@dataclass
class CameraParams:
    """Camera calibration parameters"""
    focal_length: float
    principal_point: Tuple[float, float]
    distortion: np.ndarray
    zoom_factor: float

@dataclass
class CameraSetup:
    """Stereo camera configuration"""
    baseline: float  # Distance between cameras in meters
    camera1: CameraParams  # 2x zoom camera
    camera2: CameraParams  # 20x zoom camera
    rotation_matrix: np.ndarray  # Rotation between cameras
    translation_vector: np.ndarray  # Translation between cameras

class UAVDetector:
    """Detects UAV in video frames using various methods"""
    
    def __init__(self, method='yolo'):
        self.method = method
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2()
        
    def detect_motion_based(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect UAV using motion detection"""
        fg_mask = self.background_subtractor.apply(frame)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, np.ones((20, 20), np.uint8))
        
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
            
        # Find largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        if area < 100:  # Minimum area threshold
            return None
            
        x, y, w, h = cv2.boundingRect(largest_contour)
        return (x, y, w, h)
    
    def detect_blob(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect UAV using blob detection"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        params = cv2.SimpleBlobDetector_Params()
        params.filterByArea = True
        params.minArea = 50
        params.filterByCircularity = False
        params.filterByConvexity = False
        
        detector = cv2.SimpleBlobDetector_create(params)
        keypoints = detector.detect(gray)
        
        if not keypoints:
            return None
            
        kp = keypoints[0]
        size = int(kp.size)
        x, y = int(kp.pt[0]), int(kp.pt[1])
        return (x - size//2, y - size//2, size, size)

class StereoTriangulation:
    """Performs 3D triangulation from stereo camera pair"""
    
    def __init__(self, camera_setup: CameraSetup):
        self.setup = camera_setup
        self._build_projection_matrices()
        
    def _build_projection_matrices(self):
        """Build projection matrices for both cameras"""
        # Camera 1 projection matrix (reference camera)
        K1 = np.array([
            [self.setup.camera1.focal_length, 0, self.setup.camera1.principal_point[0]],
            [0, self.setup.camera1.focal_length, self.setup.camera1.principal_point[1]],
            [0, 0, 1]
        ])
        self.P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
        
        # Camera 2 projection matrix
        K2 = np.array([
            [self.setup.camera2.focal_length, 0, self.setup.camera2.principal_point[0]],
            [0, self.setup.camera2.focal_length, self.setup.camera2.principal_point[1]],
            [0, 0, 1]
        ])
        R = self.setup.rotation_matrix
        t = self.setup.translation_vector.reshape(3, 1)
        self.P2 = K2 @ np.hstack([R, t])
        
    def triangulate_point(self, point1: Tuple[float, float], 
                         point2: Tuple[float, float]) -> np.ndarray:
        """
        Triangulate 3D position from 2D points in both cameras
        
        Args:
            point1: (x, y) in camera 1
            point2: (x, y) in camera 2
            
        Returns:
            3D position [x, y, z] in meters
        """
        points_4d = cv2.triangulatePoints(
            self.P1, self.P2,
            np.array(point1, dtype=float),
            np.array(point2, dtype=float)
        )
        
        # Convert from homogeneous to 3D coordinates
        points_3d = points_4d[:3] / points_4d[3]
        return points_3d.flatten()
    
    def calculate_distance(self, point_3d: np.ndarray) -> float:
        """Calculate Euclidean distance to point"""
        return np.linalg.norm(point_3d)

class UAVTracker:
    """Main tracking system coordinating detection and triangulation"""
    
    def __init__(self, video_path1: str, video_path2: str, 
                 camera_setup: CameraSetup, detector_method='motion'):
        self.cap1 = cv2.VideoCapture(video_path1)
        self.cap2 = cv2.VideoCapture(video_path2)
        self.detector = UAVDetector(method=detector_method)
        self.triangulator = StereoTriangulation(camera_setup)
        self.trajectory = []
        
    def get_center_point(self, bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
        """Get center point from bounding box"""
        x, y, w, h = bbox
        return (x + w/2, y + h/2)
    
    def process_frame_pair(self) -> Optional[dict]:
        """Process one frame from each camera"""
        ret1, frame1 = self.cap1.read()
        ret2, frame2 = self.cap2.read()
        
        if not ret1 or not ret2:
            return None
            
        # Detect UAV in both frames
        bbox1 = self.detector.detect_motion_based(frame1)
        bbox2 = self.detector.detect_motion_based(frame2)
        
        if bbox1 is None or bbox2 is None:
            return {
                'frame1': frame1,
                'frame2': frame2,
                'detection': False
            }
        
        # Get center points
        point1 = self.get_center_point(bbox1)
        point2 = self.get_center_point(bbox2)
        
        # Triangulate 3D position
        position_3d = self.triangulator.triangulate_point(point1, point2)
        distance = self.triangulator.calculate_distance(position_3d)
        
        # Store trajectory
        self.trajectory.append(position_3d.tolist())
        
        # Draw on frames
        self._draw_detection(frame1, bbox1, position_3d, distance)
        self._draw_detection(frame2, bbox2, position_3d, distance)
        
        return {
            'frame1': frame1,
            'frame2': frame2,
            'detection': True,
            'bbox1': bbox1,
            'bbox2': bbox2,
            'position_3d': position_3d,
            'distance': distance
        }
    
    def _draw_detection(self, frame, bbox, position_3d, distance):
        """Draw detection results on frame"""
        x, y, w, h = bbox
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        text = f"Dist: {distance:.2f}m"
        cv2.putText(frame, text, (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        pos_text = f"XYZ: [{position_3d[0]:.2f}, {position_3d[1]:.2f}, {position_3d[2]:.2f}]"
        cv2.putText(frame, pos_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    def run(self, display=True, save_trajectory=True):
        """Run the tracking system"""
        frame_count = 0
        
        while True:
            result = self.process_frame_pair()
            
            if result is None:
                break
                
            frame_count += 1
            
            if display:
                cv2.imshow('Camera 1 (2x)', result['frame1'])
                cv2.imshow('Camera 2 (20x)', result['frame2'])
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            if result['detection']:
                print(f"Frame {frame_count}: Position: {result['position_3d']}, "
                      f"Distance: {result['distance']:.2f}m")
        
        if save_trajectory:
            with open('uav_trajectory.json', 'w') as f:
                json.dump(self.trajectory, f, indent=2)
            print(f"Trajectory saved with {len(self.trajectory)} points")
        
        self.cleanup()
    
    def cleanup(self):
        """Release resources"""
        self.cap1.release()
        self.cap2.release()
        cv2.destroyAllWindows()

def calibrate_cameras(calibration_images_path: str) -> CameraSetup:
    """
    Calibrate stereo camera setup using checkerboard images
    This is a placeholder - implement with actual calibration images
    """
    # Example calibration values - replace with actual calibrated values
    camera1 = CameraParams(
        focal_length=800.0,  # pixels
        principal_point=(640.0, 360.0),  # pixels (for 1280x720)
        distortion=np.zeros(5),
        zoom_factor=2.0
    )
    
    camera2 = CameraParams(
        focal_length=8000.0,  # 10x focal length for 20x zoom
        principal_point=(640.0, 360.0),
        distortion=np.zeros(5),
        zoom_factor=20.0
    )
    
    # Baseline between cameras (less than 1 meter)
    baseline = 0.5  # meters
    
    # Assume cameras are aligned (identity rotation, horizontal translation)
    rotation_matrix = np.eye(3)
    translation_vector = np.array([baseline, 0, 0])
    
    return CameraSetup(
        baseline=baseline,
        camera1=camera1,
        camera2=camera2,
        rotation_matrix=rotation_matrix,
        translation_vector=translation_vector
    )

# Example usage
if __name__ == "__main__":
    # Setup camera calibration
    camera_setup = calibrate_cameras("calibration_images/")
    
    # Initialize tracker
    tracker = UAVTracker(
        video_path1="videos/drone_main.mp4",  # 2x zoom camera
        video_path2="videos/drone_zoom.mp4",  # 20x zoom camera
        camera_setup=camera_setup,
        detector_method='motion'
    )
    
    # Run tracking
    tracker.run(display=True, save_trajectory=True)
