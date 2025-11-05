#!/usr/bin/env python3
"""
RealSense Mini Pipeline
Streams depth, color, and IMU data (if available) with synchronized timestamps
Compatible with D435, D435i, D455, and other RealSense cameras
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import time
from datetime import datetime
import os

class RealSensePipeline:
    def __init__(self, width=640, height=480, fps=30):
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = None
        self.config = None
        self.align = None
        self.has_imu = False
        self.output_dir = f"realsense_output_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
    def setup(self):
        """Initialize RealSense pipeline"""
        print("🔧 Setting up RealSense pipeline...")
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        print(f"📁 Output directory: {self.output_dir}")
        
        # Configure streams
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        
        # Enable depth and color streams
        self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        
        # Try to enable IMU streams (will fail gracefully if not available)
        try:
            self.config.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, 250)
            self.config.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f, 200)
            print("📡 IMU sensors detected - will capture accel/gyro data")
            self.has_imu = True
        except Exception as e:
            print("ℹ️  No IMU sensors detected (normal for D435 without 'i')")
            self.has_imu = False
        
        # Start pipeline
        profile = self.pipeline.start(self.config)
        
        # Create alignment object (align depth to color)
        align_to = rs.stream.color
        self.align = rs.align(align_to)
        
        # Get device info
        device = profile.get_device()
        device_name = device.get_info(rs.camera_info.name)
        serial = device.get_info(rs.camera_info.serial_number)
        firmware = device.get_info(rs.camera_info.firmware_version)
        
        print(f"✅ Device: {device_name}")
        print(f"✅ Serial: {serial}")
        print(f"✅ Firmware: {firmware}")
        
        # Check what sensors are available
        sensors = device.query_sensors()
        print(f"✅ Available sensors: {len(sensors)}")
        for sensor in sensors:
            print(f"   - {sensor.get_info(rs.camera_info.name)}")
        
        # Warm up
        print("🔥 Warming up camera (3 seconds)...")
        for _ in range(30):
            self.pipeline.wait_for_frames()
        
        print("✅ Pipeline ready!\n")
        
    def run(self, duration_sec=10):
        """Run pipeline and capture data"""
        print(f"🎬 Recording for {duration_sec} seconds...")
        print("=" * 80)
        
        start_time = time.time()
        frame_count = 0
        imu_count = 0
        
        # Open log file
        log_path = os.path.join(self.output_dir, "stream_log.txt")
        with open(log_path, 'w') as log:
            log.write("RealSense Stream Log\n")
            log.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            log.write(f"IMU Available: {self.has_imu}\n")
            log.write("=" * 80 + "\n\n")
            
            try:
                while time.time() - start_time < duration_sec:
                    # Wait for frames
                    frames = self.pipeline.wait_for_frames()
                    
                    # Get timestamp
                    timestamp = frames.get_timestamp()
                    elapsed = time.time() - start_time
                    
                    # Align depth to color
                    aligned_frames = self.align.process(frames)
                    
                    # Get aligned frames
                    depth_frame = aligned_frames.get_depth_frame()
                    color_frame = aligned_frames.get_color_frame()
                    
                    if not depth_frame or not color_frame:
                        continue
                    
                    # Convert to numpy arrays
                    depth_image = np.asanyarray(depth_frame.get_data())
                    color_image = np.asanyarray(color_frame.get_data())
                    
                    # Get depth at center point
                    center_x, center_y = self.width // 2, self.height // 2
                    center_depth = depth_frame.get_distance(center_x, center_y)
                    
                    # Get depth statistics
                    depth_scale = depth_frame.get_units()
                    min_depth = np.min(depth_image[depth_image > 0]) * depth_scale if np.any(depth_image > 0) else 0
                    max_depth = np.max(depth_image) * depth_scale
                    
                    # Check for IMU data (only if available)
                    accel_data = None
                    gyro_data = None
                    
                    if self.has_imu:
                        if frames.first_or_default(rs.stream.accel):
                            accel_frame = frames.first_or_default(rs.stream.accel)
                            accel_data = accel_frame.as_motion_frame().get_motion_data()
                            
                        if frames.first_or_default(rs.stream.gyro):
                            gyro_frame = frames.first_or_default(rs.stream.gyro)
                            gyro_data = gyro_frame.as_motion_frame().get_motion_data()
                    
                    # Log frame data
                    frame_count += 1
                    log_msg = f"[{elapsed:.3f}s] Frame {frame_count:04d} | "
                    log_msg += f"TS: {timestamp:.2f}ms | "
                    log_msg += f"Center: {center_depth:.3f}m | "
                    log_msg += f"Range: {min_depth:.3f}-{max_depth:.3f}m | "
                    log_msg += f"Color: {color_image.shape} | "
                    log_msg += f"Depth: {depth_image.shape}"
                    
                    if accel_data:
                        log_msg += f" | Accel: [{accel_data.x:.2f}, {accel_data.y:.2f}, {accel_data.z:.2f}]"
                        imu_count += 1
                        
                    if gyro_data:
                        log_msg += f" | Gyro: [{gyro_data.x:.2f}, {gyro_data.y:.2f}, {gyro_data.z:.2f}]"
                    
                    print(log_msg)
                    log.write(log_msg + "\n")
                    log.flush()
                    
                    # Visualize (every 10 frames to reduce overhead)
                    if frame_count % 10 == 0:
                        # Apply colormap to depth
                        depth_colormap = cv2.applyColorMap(
                            cv2.convertScaleAbs(depth_image, alpha=0.03), 
                            cv2.COLORMAP_JET
                        )
                        
                        # Stack horizontally
                        images = np.hstack((color_image, depth_colormap))
                        
                        # Add text overlay
                        cv2.putText(images, f"Frame: {frame_count}", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(images, f"Center Depth: {center_depth:.2f}m", (10, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        if self.has_imu and accel_data:
                            cv2.putText(images, f"IMU Active", (10, 90),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        # Save sample frames
                        if frame_count in [1, 30, 60, 90, 150, 200, 250, 300]:
                            frame_path = os.path.join(self.output_dir, f"frame_{frame_count:04d}.png")
                            cv2.imwrite(frame_path, images)
                            print(f"    💾 Saved frame: frame_{frame_count:04d}.png")
                        
                        # Display
                        cv2.imshow('RealSense | Color (Left) | Depth (Right) | Press Q to quit', images)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('q') or key == ord('Q'):
                            print("\n⚠️  Stopped by user (pressed Q)")
                            break
                            
            except KeyboardInterrupt:
                print("\n⚠️  Stopped by user (Ctrl+C)")
            except Exception as e:
                print(f"\n❌ Error: {e}")
                import traceback
                log.write(f"\nError: {e}\n")
                log.write(traceback.format_exc())
            finally:
                log.write("\n" + "=" * 80 + "\n")
                log.write(f"Ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                log.write(f"Total Frames: {frame_count}\n")
                log.write(f"IMU Samples: {imu_count}\n")
                log.write(f"Duration: {time.time() - start_time:.2f}s\n")
        
        print("=" * 80)
        print(f"✅ Captured {frame_count} frames", end="")
        if self.has_imu:
            print(f" and {imu_count} IMU samples")
        else:
            print()
        print(f"📊 Average FPS: {frame_count / (time.time() - start_time):.1f}")
        print(f"💾 All data saved to: {self.output_dir}")
        
    def cleanup(self):
        """Stop pipeline and cleanup"""
        if self.pipeline:
            self.pipeline.stop()
        cv2.destroyAllWindows()
        print("\n🧹 Pipeline stopped cleanly")

def check_dependencies():
    """Check if required packages are installed"""
    print("🔍 Checking dependencies...")
    
    all_installed = True
    
    try:
        import pyrealsense2 as rs
        print(f"✅ pyrealsense2 version: {rs.__version__}")
    except ImportError:
        print("❌ pyrealsense2 not installed")
        print("   Install with: pip install pyrealsense2")
        all_installed = False
    
    try:
        import cv2
        print(f"✅ opencv-python version: {cv2.__version__}")
    except ImportError:
        print("❌ opencv-python not installed")
        print("   Install with: pip install opencv-python")
        all_installed = False
    
    try:
        import numpy
        print(f"✅ numpy version: {numpy.__version__}")
    except ImportError:
        print("❌ numpy not installed")
        print("   Install with: pip install numpy")
        all_installed = False
    
    if all_installed:
        print("✅ All dependencies installed!\n")
    else:
        print("\n⚠️  Missing dependencies detected")
        print("Install all at once with:")
        print("pip install pyrealsense2 opencv-python numpy\n")
    
    return all_installed

def main():
    """Main function"""
    print("\n" + "=" * 80)
    print("RealSense Mini Pipeline - Universal Camera Support")
    print("Compatible with D435, D435i, D455, and other RealSense models")
    print("=" * 80 + "\n")
    
    # Check dependencies
    if not check_dependencies():
        print("⚠️  Please install missing dependencies and try again")
        return
    
    # Initialize pipeline
    pipeline = RealSensePipeline(width=640, height=480, fps=30)
    
    try:
        # Setup
        pipeline.setup()
        
        # Run for 10 seconds (change duration here if needed)
        print("💡 Tip: Press 'Q' in the video window to stop early\n")
        pipeline.run(duration_sec=10)
        
    except RuntimeError as e:
        print(f"\n❌ Camera Error: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure RealSense camera is plugged into USB 3.0 port (blue port)")
        print("2. Try unplugging and plugging back in")
        print("3. Close any other programs using the camera (RealSense Viewer, etc.)")
        print("4. Try a different USB port")
    except Exception as e:
        print(f"\n❌ Unexpected Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        pipeline.cleanup()
    
    print("\n✨ Done! Check the output folder for your data.")
    print("📧 Send the entire output folder to see all results.\n")

if __name__ == "__main__":
    main()
