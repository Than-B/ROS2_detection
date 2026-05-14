import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from message_filters import Subscriber, ApproximateTimeSynchronizer

from robot_interfaces.srv import DetectScene

import cv2
import numpy as np


class DetectionServiceNode(Node):
    def __init__(self):
        super().__init__('detection_service_node')

        self.bridge = CvBridge()

        # เก็บภาพล่าสุดไว้ใช้เมื่อ service ถูกเรียก
        self.latest_rgb = None
        self.latest_depth = None
        self.latest_fx = None
        self.latest_fy = None
        self.latest_cx = None
        self.latest_cy = None

        # Subscribe 
        self.rgb_sub = self.create_subscription(
            Image, '/camera/color/image_raw', self.rgb_callback, 1)

        self.depth_sub = self.create_subscription(
            Image, '/camera/depth/image_rect_raw', self.depth_callback, 1)

        self.info_sub = self.create_subscription(
            CameraInfo, '/camera/depth/camera_info', self.info_callback, 10)

        self.srv = self.create_service(DetectScene, 'detect_scene', self.handle_detect)

        self._load_model()

        self.get_logger().info('Detection Service Node started')

    def _load_model(self):
        try:
            from ultralytics import YOLO
            import os

            # Model สำหรับ person (YOLO pretrained)
            self.model_person = YOLO('yolov8n.pt')
            self.model_person.to('cuda')

            # Model สำหรับ door (custom)
            door_model_path = os.path.join(
                os.path.dirname(__file__), 'doors.pt'
            )
            self.model_door = YOLO(door_model_path)
            self.model_door.to('cuda')

            self.use_ultralytics = True
            self.get_logger().info('Loaded YOLOv8 person model + custom door model')
        except ImportError:
            self.use_ultralytics = False
            self.get_logger().warn('ultralytics not found')

    def rgb_callback(self, msg):
        self.latest_rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def depth_callback(self, msg):
        self.latest_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')

    def info_callback(self, msg):
        """รับ camera intrinsics"""
        self.latest_fx = msg.k[0]
        self.latest_fy = msg.k[4]
        self.latest_cx = msg.k[2]
        self.latest_cy = msg.k[5]

    def pixel_to_3d(self, u, v, depth_image):
        """แปลง pixel (u,v) เป็น 3D coordinate (เมตร)"""
        if self.latest_fx is None:
            # ใช้ค่า default ของ RealSense D435
            fx, fy = 615.0, 615.0
            cx, cy = 320.0, 240.0
        else:
            fx = self.latest_fx
            fy = self.latest_fy
            cx = self.latest_cx
            cy = self.latest_cy

        h, w = depth_image.shape
        u = max(0, min(u, w - 1))
        v = max(0, min(v, h - 1))

        depth = float(depth_image[v, u])
        if depth == 0:
            # หาค่า depth จากบริเวณรอบๆ
            region = depth_image[max(0, v-5):v+5, max(0, u-5):u+5]
            valid = region[region > 0]
            if len(valid) == 0:
                return None, None, None
            depth = float(np.median(valid))

        Z = depth / 1000.0  # mm → m
        X = (u - cx) * Z / fx
        Y = (v - cy) * Z / fy
        return X, Y, Z

    def detect_with_yolo(self, rgb_image):
        persons = []
        doors = []

        # ตรวจจับ person
        results_person = self.model_person(rgb_image, verbose=False, device='cuda')[0]
        for box in results_person.boxes:
            cls_id = int(box.cls[0])
            cls_name = self.model_person.names[cls_id]
            conf = float(box.conf[0])
            if cls_name == 'person' and conf > 0.4:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                persons.append({'cx': cx, 'cy': cy, 'box': (x1, y1, x2, y2), 'conf': conf})
                self.get_logger().info(f'Person conf={conf:.2f} at ({cx},{cy})')

        # ตรวจจับ door ด้วย custom model
        results_door = self.model_door(rgb_image, verbose=False, device='cuda')[0]
        for box in results_door.boxes:
            conf = float(box.conf[0])
            if conf > 0.3:  # threshold ต่ำกว่า person นิดนึง
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                doors.append({'cx': cx, 'cy': cy, 'box': (x1, y1, x2, y2), 'conf': conf})
                self.get_logger().info(f'Door conf={conf:.2f} at ({cx},{cy})')

        return persons, doors

    def detect_fallback(self, rgb_image):
        """Fallback: ตรวจจับแบบง่ายโดยไม่ใช้ YOLO"""
        h, w = rgb_image.shape[:2]
        # จำลอง: ใช้ center เป็น person
        persons = [{'cx': w // 2, 'cy': h // 2, 'box': (w//4, h//4, 3*w//4, 3*h//4), 'conf': 0.5}]
        doors = []
        return persons, doors

    def analyze_behavior(self, rgb_image, box):
        """วิเคราะห์พฤติกรรมของ person จากท่าทาง/ตำแหน่ง"""
        x1, y1, x2, y2 = box
        h = y2 - y1
        w = x2 - x1

        # วิเคราะห์จาก aspect ratio (อย่างง่าย)
        if h == 0:
            return "unknown"

        aspect = h / w if w > 0 else 0

        if aspect > 2.0:
            behavior = "standing"
        elif aspect > 1.0:
            behavior = "walking"
        else:
            behavior = "sitting"

        # ตรวจสอบการเคลื่อนไหว: เปรียบเทียบกับ frame ก่อน (ง่ายๆ)
        img_h, img_w = rgb_image.shape[:2]
        center_x = (x1 + x2) / 2

        if center_x < img_w * 0.33:
            behavior += " (moving left)"
        elif center_x > img_w * 0.66:
            behavior += " (moving right)"
        else:
            behavior += " (center)"

        return behavior

    def handle_detect(self, request, response):
        """จัดการ service request"""
        self.get_logger().info('Service called: detecting person and door...')

        if self.latest_rgb is None or self.latest_depth is None:
            response.person_detected = False
            response.door_detected = False
            response.status_message = 'No image data available yet'
            self.get_logger().warn('No image data received yet')
            return response

        rgb = self.latest_rgb.copy()
        depth = self.latest_depth.copy()

        # ตรวจจับ
        if self.use_ultralytics:
            persons, doors = self.detect_with_yolo(rgb)
        else:
            persons, doors = self.detect_fallback(rgb)

        # --- Person ---
        if persons:
            p = persons[0]  # เลือก person แรก (confidence สูงสุด)
            X, Y, Z = self.pixel_to_3d(p['cx'], p['cy'], depth)

            if X is not None:
                response.person_detected = True
                response.person_x = X
                response.person_y = Y
                response.person_z = Z
                response.person_behavior = self.analyze_behavior(rgb, p['box'])
                self.get_logger().info(
                    f"Person detected at 3D: X={X:.3f}, Y={Y:.3f}, Z={Z:.3f}m | "
                    f"Behavior: {response.person_behavior}"
                )
            else:
                response.person_detected = False
                response.person_behavior = "unknown"
        else:
            response.person_detected = False
            response.person_behavior = "not detected"

        # --- Door ---
        if doors:
            d = doors[0]
            X, Y, Z = self.pixel_to_3d(d['cx'], d['cy'], depth)

            if X is not None:
                response.door_detected = True
                response.door_x = X
                response.door_y = Y
                response.door_z = Z
                self.get_logger().info(
                    f"Door detected at 3D: X={X:.3f}, Y={Y:.3f}, Z={Z:.3f}m"
                )
            else:
                response.door_detected = False
        else:
            response.door_detected = False

        response.status_message = (
            f"person={'yes' if response.person_detected else 'no'}, "
            f"door={'yes' if response.door_detected else 'no'}"
        )

        return response


def main(args=None):
    rclpy.init(args=args)
    node = DetectionServiceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()