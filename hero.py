import open3d as od
import numpy as np
import cv2 as cv
depth = cv.imread("sample_depth_640x480.png",
                  cv.IMREAD_UNCHANGED)

intrinsic = od.camera.PinholeCameraIntrinsic(
    640,
    480,
    380.90744019,  # fx
    380.57662964,  # fy
    323.26239014,  # cx
    240.70831299   # cy
)

pcd = od.geometry.PointCloud.create_from_depth_image(
    od.geometry.Image(depth),
    intrinsic,
    depth_scale = 1000,
    depth_trunc = 5
)

cld = od.io.write_point_cloud(
    "hero.pcd",
    pcd
)

od.visualization.draw_geometries([pcd])