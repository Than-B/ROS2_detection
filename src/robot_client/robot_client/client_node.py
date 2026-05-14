import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from robot_interfaces.srv import DetectScene
import math


class RobotClientNode(Node):
    def __init__(self):
        super().__init__('robot_client_node')

        # ตำแหน่งล่าสุดที่เรียก service
        self.last_service_x = None
        self.last_service_y = None
        self.service_distance_threshold = 0.3  # เมตร

        # ตำแหน่งปัจจุบัน
        self.current_x = 0.0
        self.current_y = 0.0

        # ตรวจสอบหุ่นยนต์หยุดนิ่ง
        self.prev_x = None
        self.prev_y = None
        self.stopped_count = 0
        self.STOP_THRESHOLD = 0.01  # เมตร
        self.STOP_CONFIRM_COUNT = 5  # จำนวนครั้งที่ต้องหยุดติดต่อกัน

        # เก็บผลลัพธ์ door ล่าสุด
        self.door_x = None
        self.door_y = None
        self.door_z = None
        self.door_known = False

        # Subscribe /odom
        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )

        # Service client
        self.cli = self.create_client(DetectScene, 'detect_scene')
        self.get_logger().info('Waiting for detect_scene service...')
        while not self.cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Service not available, waiting...')
        self.get_logger().info('Service connected!')

        # Timer สำหรับตรวจสอบ stop status
        self.timer = self.create_timer(0.5, self.check_stop_status)

        self.get_logger().info('Robot Client Node started')

    def odom_callback(self, msg):
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y

        self.get_logger().info(
            f'[ODOM] Position: x={self.current_x:.3f}, y={self.current_y:.3f}'
        )

        # ตรวจสอบว่าควรเรียก service หรือไม่ (ทุก 0.3 เมตร)
        if self.last_service_x is None:
            # ครั้งแรก
            self._call_service()
            self.last_service_x = self.current_x
            self.last_service_y = self.current_y
        else:
            dist = math.sqrt(
                (self.current_x - self.last_service_x) ** 2 +
                (self.current_y - self.last_service_y) ** 2
            )
            if dist >= self.service_distance_threshold:
                self.get_logger().info(f'[TRIGGER] Moved {dist:.3f}m → calling service')
                self._call_service()
                self.last_service_x = self.current_x
                self.last_service_y = self.current_y

        # อัปเดต stop detection
        if self.prev_x is not None:
            d = math.sqrt(
                (self.current_x - self.prev_x) ** 2 +
                (self.current_y - self.prev_y) ** 2
            )
            if d < self.STOP_THRESHOLD:
                self.stopped_count += 1
            else:
                self.stopped_count = 0
        self.prev_x = self.current_x
        self.prev_y = self.current_y

    def _call_service(self):
        """เรียก detect_scene service แบบ async"""
        req = DetectScene.Request()
        future = self.cli.call_async(req)
        future.add_done_callback(self.service_response_callback)

    def service_response_callback(self, future):
        """รับผลลัพธ์จาก service"""
        try:
            response = future.result()
        except Exception as e:
            self.get_logger().error(f'Service call failed: {e}')
            return

        self.get_logger().info('=' * 50)
        self.get_logger().info('[SERVICE RESULT]')
        self.get_logger().info(f'  Status: {response.status_message}')

        if response.person_detected:
            self.get_logger().info(
                f'  Person @ 3D: X={response.person_x:.3f}, '
                f'Y={response.person_y:.3f}, Z={response.person_z:.3f} m'
            )
            self.get_logger().info(f'  Behavior: {response.person_behavior}')
        else:
            self.get_logger().info('  Person: NOT DETECTED')

        if response.door_detected:
            self.door_x = response.door_x
            self.door_y = response.door_y
            self.door_z = response.door_z
            self.door_known = True
            self.get_logger().info(
                f'  Door @ 3D: X={response.door_x:.3f}, '
                f'Y={response.door_y:.3f}, Z={response.door_z:.3f} m'
            )
        else:
            self.get_logger().info('  Door: NOT DETECTED')

        self.get_logger().info('=' * 50)

    def check_stop_status(self):
        """ตรวจสอบสถานะการหยุดของหุ่นยนต์"""
        is_stopped = self.stopped_count >= self.STOP_CONFIRM_COUNT

        if is_stopped:
            self.get_logger().info('[STATUS] Robot is STOPPED')

            if self.door_known:
                # คำนวณระยะทางระหว่าง robot กับ door (ใน camera frame)
                # door_z คือระยะตรงหน้า (Z axis ของกล้อง)
                dist_to_door = self.door_z  # ระยะตรงในแนวกล้อง (เมตร)
                self.get_logger().info(
                    f'[DISTANCE] Robot to Door: {dist_to_door:.3f} m '
                    f'(Door 3D: X={self.door_x:.3f}, Y={self.door_y:.3f}, Z={self.door_z:.3f})'
                )
            else:
                self.get_logger().info('[STATUS] Door position not known yet')
        else:
            self.get_logger().info(
                f'[STATUS] Robot is MOVING '
                f'(pos: x={self.current_x:.3f}, y={self.current_y:.3f})'
            )


def main(args=None):
    rclpy.init(args=args)
    node = RobotClientNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()