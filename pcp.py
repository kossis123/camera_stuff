import open3d as od
import numpy as np
import freenect
import cv2 as cv

intrinsic = od.camera.PinholeCameraIntrinsic(
    640,
    480,
    594.21,
    591.04,
    339.5,
    242.7
)

vis = od.visualization.Visualizer()
vis.create_window("Kinect Live Point Cloud")

depth, timestamp = freenect.sync_get_depth(
    format=freenect.DEPTH_MM
)

rgb, timestamp = freenect.sync_get_video(
    format=freenect.VIDEO_RGB
)

depth_o3d = od.geometry.Image(
    depth.astype(np.uint16)
)

rgb_o3d = od.geometry.Image(
    rgb.astype(np.uint8)
)

rgbd = od.geometry.RGBDImage.create_from_color_and_depth(
    rgb_o3d,
    depth_o3d,
    depth_scale=1000.0,
    depth_trunc=5.0,
    convert_rgb_to_intensity=False
)

pcd = od.geometry.PointCloud.create_from_rgbd_image(
    rgbd,
    intrinsic
)

camera_frame = od.geometry.TriangleMesh.create_coordinate_frame(
    0.5
)

print("Points:", len(pcd.points))

vis.add_geometry(pcd)
vis.add_geometry(camera_frame)

vis.reset_view_point(True)

view_control = vis.get_view_control()

view_control.set_front([0, 0, 1])
view_control.set_lookat([0, 0, 1])
view_control.set_up([0, -1, 0])
view_control.set_zoom(0.5)

try:

    while True:

        depth, timestamp = freenect.sync_get_depth(
            format=freenect.DEPTH_MM
        )

        rgb, timestamp = freenect.sync_get_video(
            format=freenect.VIDEO_RGB
        )

        depth_normalized = cv.normalize(
            depth,
            None,
            0,
            255,
            cv.NORM_MINMAX
        ).astype(np.uint8)

        cv.imshow("Kinect Depth", depth_normalized)

        depth_o3d = od.geometry.Image(
            depth.astype(np.uint16)
        )

        rgb_o3d = od.geometry.Image(
            rgb.astype(np.uint8)
        )

        rgbd = od.geometry.RGBDImage.create_from_color_and_depth(
            rgb_o3d,
            depth_o3d,
            depth_scale=1000.0,
            depth_trunc=5.0,
            convert_rgb_to_intensity=False
        )

        new_pcd = od.geometry.PointCloud.create_from_rgbd_image(
            rgbd,
            intrinsic
        )

        pcd.points = new_pcd.points
        pcd.colors = new_pcd.colors

        print(
            "Valid depth pixels:",
            np.count_nonzero(depth),
            "/",
            depth.size
        )

        vis.update_geometry(pcd)

        if not vis.poll_events():
            break

        vis.update_renderer()

        if cv.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    pass

finally:

    freenect.sync_stop()

    vis.destroy_window()
    cv.destroyAllWindows()

    print("Kinect stopped.")