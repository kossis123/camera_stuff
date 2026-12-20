import numpy as np
import cv2 as cv
import open3d as od
import copy
cube1 = od.geometry.TriangleMesh.create_box(
    width = 1.0,
    height=1.0,
    depth=1.0
)

cube2 = od.geometry.TriangleMesh.create_box(
    width=1.0,
    height=1.0,
    depth=1.0
)

frame = od.geometry.TriangleMesh.create_coordinate_frame(
    1.0
)

pcd1 = cube1.sample_points_uniformly(
    1000000
)

pcd2 = cube2.sample_points_uniformly(
    1000000
)

T = np.eye(4)

T[:3,3] = [4,0,0]

pcd2.transform(T)

pcd1.paint_uniform_color(
    [1,0,0]
)

pcd2.paint_uniform_color(
    [0,1,0]
)

init = np.eye(4)
init[:3, 3] = [-1.0, 0, 0]

result = od.pipelines.registration.registration_icp(
    pcd2,
    pcd1,
    0.5,
    init,
    od.pipelines.registration.TransformationEstimationPointToPoint()
)

pcd3 = copy.deepcopy(pcd2)
pcd3.transform(result.transformation)

print(result.transformation)
print("Fitness:", result.fitness)
print("RMSE:", result.inlier_rmse)

od.visualization.draw_geometries(
    [pcd1, pcd2, frame],
    window_name="Original"
)

od.visualization.draw_geometries(
    [pcd1, pcd3, frame],
    window_name="Aligned"
)