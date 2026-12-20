import cv2 as cv
import open3d as od
import numpy as np

cube1 = od.geometry.TriangleMesh.create_box(
    width=11,
    height=11.0,
    depth=0.6
)

frame = od.geometry.TriangleMesh.create_coordinate_frame(1)

cube2 = od.geometry.TriangleMesh.create_box(
    width=10.5,
    height=10.5,
    depth=0.5
)

cube3 = od.geometry.TriangleMesh.create_box(
    width = 3,
    height = 3,
    depth = 0.05
)

cube3.translate([4 , 4, 0.5])
cube2.translate([0.25, 0.25, 0.25])

cube1_ = od.t.geometry.TriangleMesh.from_legacy(cube1)
cube2_ = od.t.geometry.TriangleMesh.from_legacy(cube2)

final = cube1_.boolean_difference(cube2_)

hero = final.to_legacy()

pcd = hero.sample_points_uniformly(1000000)
pcd2 = cube3.sample_points_uniformly(1000000)
od.visualization.draw_geometries([pcd, frame, pcd2])