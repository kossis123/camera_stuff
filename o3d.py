import open3d as od
import numpy as np

x = np.random.rand(100,3)
pcd = od.geometry.PointCloud()
pcd.points = od.utility.Vector3dVector(x)
od.visualization.draw_geometries([pcd])