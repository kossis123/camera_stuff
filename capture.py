import ctypes
import time
import open3d as o3d
import numpy as np

lib = ctypes.CDLL("libfreenect_sync.so")

lib.freenect_sync_get_depth.argtypes = [
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_int,
    ctypes.c_int
]

lib.freenect_sync_get_depth.restype = ctypes.c_int

lib.freenect_sync_stop.argtypes = []
lib.freenect_sync_stop.restype = None

WIDTH = 640
HEIGHT = 480
DEVICE_INDEX = 0

intrinsic = o3d.camera.PinholeCameraIntrinsic(
    WIDTH,
    HEIGHT,
    594.21,
    591.04,
    339.5,
    242.7
)


def get_kinect_depth():

    depth_ptr = ctypes.c_void_p()
    timestamp = ctypes.c_uint32()

    result = lib.freenect_sync_get_depth(
        ctypes.byref(depth_ptr),
        ctypes.byref(timestamp),
        DEVICE_INDEX,
        5
    )

    if result != 0 or not depth_ptr.value:
        raise RuntimeError("Kinect depth capture failed")

    depth = np.ctypeslib.as_array(
        (ctypes.c_uint16 * (WIDTH * HEIGHT)).from_address(
            depth_ptr.value
        )
    ).reshape(HEIGHT, WIDTH).copy()

    return depth


vis = o3d.visualization.Visualizer()
vis.create_window("Kinect Live Point Cloud")

depth = get_kinect_depth()

depth_o3d = o3d.geometry.Image(depth)

pcd = o3d.geometry.PointCloud.create_from_depth_image(
    depth_o3d,
    intrinsic,
    depth_scale=1000.0,
    depth_trunc=5.0
)

pcd.paint_uniform_color([0.7, 0.7, 0.7])

camera_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
    size=0.5
)

vis.add_geometry(pcd)
vis.add_geometry(camera_frame)

vis.reset_view_point(True)

print("Initial points:", len(pcd.points))

try:

    while True:

        depth = get_kinect_depth()

        depth_o3d = o3d.geometry.Image(depth)

        new_pcd = o3d.geometry.PointCloud.create_from_depth_image(
            depth_o3d,
            intrinsic,
            depth_scale=1000.0,
            depth_trunc=5.0
        )

        new_pcd.paint_uniform_color([0.7, 0.7, 0.7])

        pcd.points = new_pcd.points
        pcd.colors = new_pcd.colors

        vis.update_geometry(pcd)

        if not vis.poll_events():
            break

        vis.update_renderer()

except KeyboardInterrupt:
    pass

finally:

    lib.freenect_sync_stop()

    vis.destroy_window()

    print("Kinect stopped")