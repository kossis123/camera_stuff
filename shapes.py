import open3d as od
import cv2 as cv
import numpy as np

cube = od.geometry.TriangleMesh.create_box(
    width = 1.0,
    height= 0.6
)

cylinder =  od.geometry.TriangleMesh.create_cylinder(
    radius = 1.0,
    height = 1.0
)

frame = od.geometry.TriangleMesh.create_coordinate_frame(
    1.0,
    origin = [3,0,0]
)

pcd = cube.sample_points_uniformly(
    100000
)

od.visualization.draw_geometries([frame])
od.visualization.draw_geometries([pcd,frame])
od.visualization.draw_geometries([cylinder, cube])