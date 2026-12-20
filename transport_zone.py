import depthai as thai
import cv2 as cv
import rclpy
import freenect
import numpy as np
from rclpy.node import Node
from interfaces.srv import Startzone
from ultralytics import YOLO
# robotc/robocon/robocon27/freewheel
ROI_1 = (
    ((100, 100), (400, 400)),
    ((270, 100), (420, 250)),
    ((100, 270), (250, 420)),
    ((270, 270), (420, 420))
)

transport_zone_width = 1.0 #total width of the transport zone 
robot_depth = 1.0  #distance of the robot from the box 
depth_range = [robot_depth, transport_zone_width] #valid range for depth calculation
stacked_box_height = 7.0

class hero(Node):
    def __init__(self):
        super().__init__("koshish")

        self.declare_parameter("device", 1)
        self.device = self.get_parameter("device").value

        self.oak_device = None
        self.rgb_queue = None
        self.depth_queue = None
        self.cap = None

        if self.device == 1:
            self.setup_build()

        elif self.device == 2:
            self.get_logger().info("Using Kinect ")

        elif self.device == 3:
            self.get_logger().info("Using Laptop Camera")

            self.cap = cv.VideoCapture(0)

            if not self.cap.isOpened():
                raise RuntimeError("Cannot open laptop camera")

        else:
            raise ValueError("Invalid device. Choose 1, 2 or 3")

        self.model = YOLO(
            '/home/iamironman/Desktop/robocon_27_cv/runs/detect/train/weights/main.pt'
        )

        self.pub_ = self.create_service(
            Startzone,
            "/start",
            self.process_callback
        )

        self.detected_obj_model = {
            "sky_block": [],
            "red_box": [],
            "blue_box": []
        }

        self.detected_obj_segm = {
            "sky_block": [],
            "red_box": [],
            "blue_box": []
        }

        (self.x, self.y) = (None, None)
        (self.h, self.w) = (None, None)

        self.camera_matrix = {
            "fx": 642.78131104,
            "fy": 642.22302246,
            "cx": 545.50524902,
            "cy": 541.1953125
        }

        self.LOWER_RED_1 = np.array([0, 150, 80])
        self.UPPER_RED_1 = np.array([10, 255, 255])

        self.LOWER_RED_2 = np.array([170, 150, 80])
        self.UPPER_RED_2 = np.array([180, 255, 255])

        self.LOWER_BLUE = np.array([90, 100, 50])
        self.UPPER_BLUE = np.array([130, 255, 255])
        
    def process_callback(self, request, response):

        frame = None
        depth = None

        self.request = request.request

        for key in self.detected_obj_model:
            self.detected_obj_model[key].clear()

        for key in self.detected_obj_segm:
            self.detected_obj_segm[key].clear()

        if self.device == 1:
            rgb_packet = self.rgb_queue.tryGet()
            depth_packet = self.depth_queue.tryGet()

            if rgb_packet is None or depth_packet is None:
                return response

            frame = rgb_packet.getCvFrame()
            depth = depth_packet.getCvFrame()

        elif self.device == 2:

            rgb, timestamp = freenect.sync_get_video(
                format=freenect.VIDEO_RGB
            )

            depth, timestamp = freenect.sync_get_depth(
                format=freenect.DEPTH_MM
            )

            if rgb is None or depth is None:
                return response

            frame = cv.cvtColor(
                rgb,
                cv.COLOR_RGB2BGR
            )

            depth = depth.copy()

        elif self.device == 3:

            ret, frame = self.cap.read()

            if not ret:
                return response

            depth = None

        region1 = self.crop(frame)
        cv.imshow("croped", region1)

        self.detect(region1)
        print(self.detected_obj_model)

        segment_region, mask = self.colour_segment(region1)

        if(self.compute(segment_region, mask, depth)):
            response.arrival = True
        else:
            response.arrival = False

        if cv.waitKey(1) & 0xFF == ord('q'):
            cv.destroyAllWindows()
            rclpy.shutdown()

        return response

    def compute(self, segment_region, region1, depth):
        validation = False
        mask = cv.cvtColor(segment_region, cv.COLOR_BGR2GRAY)

        _, mask = cv.threshold(
            mask,
            1,
            255,
            cv.THRESH_BINARY
        )

        num_labels, labels, stats, centroids = cv.connectedComponentsWithStats(
            mask,
            connectivity=8
        )

        for i in range(1, num_labels):

            x = stats[i, cv.CC_STAT_LEFT]
            y = stats[i, cv.CC_STAT_TOP]
            w = stats[i, cv.CC_STAT_WIDTH]
            h = stats[i, cv.CC_STAT_HEIGHT]
            area = stats[i, cv.CC_STAT_AREA]
            # self.get_logger().info(f"{area}")
            cx, cy = centroids[i]

            if (area > 25000 and area <32000) or (area>15000 ) :

                cv.rectangle(
                    segment_region,
                    (x, y),
                    (x+w, y+h),
                    (0, 255, 0),
                    2
                )

                cv.circle(
                    segment_region,
                    (int(cx), int(cy)),
                    2,
                    (255,0,0),
                    2   
                )

                (self.x, self.y) = (x, y)
                (self.h, self.w) = (h, w)

                cv.imshow("window", segment_region)
                depth_ = depth[int(cy), int(cx)]
                depth_m = float(depth_) / 1000.0
                self.get_logger().info(f"{depth_m}")

                pixel_height = h
                estimated_height = (pixel_height * depth_m) / self.camera_matrix["fy"]
                self.get_logger().info(f"{estimated_height}")

                if((robot_depth)<=depth_m<=(robot_depth + transport_zone_width)):
                    validation = True

                if(validation and abs(estimated_height - stacked_box_height)<0.1):
                    return True

                return False

            #     print(
            #         f"X: {x}, Y: {y}, "
            #         f"Width: {w}, Height: {h}, "
            #         f"Area: {area}"
            #     )

            # cv.imshow("window", segment_region)

    def colour_segment(self, region1):
        hsv = cv.cvtColor(region1, cv.COLOR_BGR2HSV)

        if self.request:
            mask1 = cv.inRange(hsv, self.LOWER_RED_1, self.UPPER_RED_1)
            mask2 = cv.inRange(hsv, self.LOWER_RED_2, self.UPPER_RED_2)

            final_mask = cv.bitwise_or(mask1, mask2)

        else:
            final_mask = cv.inRange(
                hsv,
                self.LOWER_BLUE,
                self.UPPER_BLUE
            )

        segmented_mask = cv.bitwise_and(
            region1,
            region1,
            mask=final_mask
        )

        return segmented_mask, final_mask

    def detect(self, region1):
        results = self.model.predict(
            region1,
            verbose=False
        )

        for result in results:
            for box in result.boxes:
                id = int(box.cls[0])
                name = result.names[id]

                if name in self.detected_obj_model:
                    self.detected_obj_model[name].append(1)

    def crop(self, frame):
        (x1, y1), (x2, y2) = ROI_1[0]
        return frame[y1:y2, x1:x2]

    def setup_build(self):

        self.pipeline = thai.Pipeline()

        self.mono1 = self.pipeline.create(
            thai.node.Camera
        ).build(thai.CameraBoardSocket.CAM_B)

        self.mono2 = self.pipeline.create(
            thai.node.Camera
        ).build(thai.CameraBoardSocket.CAM_C)

        self.rgb = self.pipeline.create(
            thai.node.Camera
        ).build(thai.CameraBoardSocket.CAM_A)

        self.stereo = self.pipeline.create(
            thai.node.StereoDepth
        )

        self.output_mono_1 = self.mono1.requestOutput(
            (1080, 1080),
            thai.ImgFrame.Type.GRAY8
        )

        self.output_mono_2 = self.mono2.requestOutput(
            (1080, 1080),
            thai.ImgFrame.Type.GRAY8
        )

        self.rgb = self.rgb.requestOutput(
            (1080, 1080),
            thai.ImgFrame.Type.RGB888i
        )

        self.output_mono_1.link(self.stereo.left)
        self.output_mono_2.link(self.stereo.right)

        self.stereo.setRectification(True)
        self.stereo.setLeftRightCheck(True)
        self.stereo.setExtendedDisparity(False)
        self.stereo.setSubpixel(True)

        self.stereo.setDepthAlign(
            thai.CameraBoardSocket.CAM_A
        )

        self.stereo.setOutputSize(1080, 1080)

        self.rgb_queue = self.rgb.createOutputQueue(
            maxSize=1,
            blocking=False
        )

        self.depth_queue = self.stereo.depth.createOutputQueue(
            maxSize=1,
            blocking=False
        )

        self.oak_device = self.pipeline.start()

    def cleanup(self):

        if self.device == 1 and self.oak_device is not None:
            self.oak_device.close()

        elif self.device == 2:
            freenect.sync_stop()

        elif self.device == 3 and self.cap is not None:
            self.cap.release()

        cv.destroyAllWindows()


def main(args=None):

    rclpy.init(args=args)

    node = hero()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.cleanup()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
