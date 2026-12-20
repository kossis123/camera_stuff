import open3d as o3d
import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt

K = np.array([
    [380.90744019,   0.0,          323.26239014],
    [  0.0,          380.57662964, 240.70831299],
    [  0.0,          0.0,            1.0       ],
])

depth = cv.imread(
    "sample_depth_640x480.png",
    cv.IMREAD_UNCHANGED
)

rgb = cv.imread(
    "Untitled.png"
)

rgb = cv.cvtColor(rgb, cv.COLOR_BGR2RGB)

fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

intrinsics = o3d.camera.PinholeCameraIntrinsic(
    640,
    480,
    fx,
    fy,
    cx,
    cy
)

rgb = o3d.geometry.Image(rgb)
depth = o3d.geometry.Image(depth) 

rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
    rgb,
    depth,
    depth_scale=1000.0,
    depth_trunc=5,
    convert_rgb_to_intensity= False
)

points = o3d.geometry.PointCloud.create_from_rgbd_image(
    rgbd,
    intrinsics
)
print(f"before {points.points}")

downsampled = o3d.geometry.PointCloud.voxel_down_sample(
    points,
    voxel_size = 0.02
)

print ("after",downsampled.points)


cleaned,indices = points.remove_statistical_outlier(
    10,
    0.1
)

croped = o3d.geometry.AxisAlignedBoundingBox(
    min_bound = np.array([-1, -1, -1]),
    max_bound= np.array([1, 1, 1])
)

cro = points.crop(croped)

points.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(
        radius=0.1,
        max_nn=30
    )
)

o3d.visualization.draw_geometries([points],window_name ="before and estimateed normal")
o3d.visualization.draw_geometries([downsampled], window_name = "after")
o3d.visualization.draw_geometries([cleaned], window_name = "cleaned")
o3d.visualization.draw_geometries([cro], window_name= "cropped")
