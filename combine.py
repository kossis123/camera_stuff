import numpy as np
import cv2 as cv
import open3d as od


import numpy as np

W, H = 640, 480

K = np.array([
    [380.90744019,   0.0,          323.26239014],
    [  0.0,          380.57662964, 240.70831299],
    [  0.0,          0.0,            1.0       ],
])

fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
image = cv.imread("Untitled.png")
image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
depth_image = cv.imread(
    "sample_depth_640x480.png",
    cv.IMREAD_UNCHANGED
)

intrinsic = od.camera.PinholeCameraIntrinsic(
    640,
    480,
    fx,
    fy,
    cx,
    cy
)

depth_ = od.geometry.Image(depth_image)
color_ = od.geometry.Image(image)

rgbd = od.geometry.RGBDImage.create_from_color_and_depth(
    color_,
    depth_,
    depth_scale=1000.0,
    depth_trunc=5,
    convert_rgb_to_intensity= False
)

pcd = od.geometry.PointCloud.create_from_rgbd_image(
    rgbd,
    intrinsic
)
od.io.write_point_cloud(
    "hero.pcd",
    pcd
)
od.visualization.draw_geometries([pcd])