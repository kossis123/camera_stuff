import numpy as np
import open3d as od

cloud = od.geometry.TriangleMesh.create_box(
    width = 1.0,
    height = 2.0,
    depth = 3.0
)

cloud.compute_vertex_normals()
# od.visualization.draw_geometries([cloud])
pcd = cloud.sample_points_uniformly(100000)

od.visualization.draw_geometries([pcd])