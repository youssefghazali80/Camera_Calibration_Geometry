"""Reusable projection and calibration functions extracted from Sheet01.ipynb."""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parent


def build_intrinsic_matrix(c, x_h, y_h, m):
    """Return a pinhole intrinsic matrix with relative vertical scale m."""
    return np.array([[c, 0, x_h], [0, c * (1 + m), y_h], [0, 0, 1]])


def project_points(points_3d, K):
    """Project camera-frame Euclidean points to image coordinates."""
    points = np.asarray(points_3d, dtype=float)
    matrix = np.asarray(K, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or matrix.shape != (3, 3):
        raise ValueError("Expected an N x 3 point array and a 3 x 3 intrinsic matrix.")
    projected = (matrix @ points.T).T
    if np.any(np.isclose(projected[:, 2], 0)):
        raise ValueError("Cannot project points at zero homogeneous depth.")
    return projected[:, :2] / projected[:, 2:3]


def get_torso2world_transform():
    # return the torso coordinate frame in world coordinates using Homogenous transforms: 
    Transformation_matrix = np.array([[1,0,0,2],
                                      [0,1,0,3],
                                      [0,0,1,1],
                                      [0,0,0,1]
                                     ])
    return Transformation_matrix

def get_camera2torso_transform():
    # return the camera coordinate frame in torso coordinates using Homogenous transforms: 
    Rotation_matrix = np.array([[1,0,0],
                                [0,0,1],
                                [0,-1,0]])
    Translation_matrix = np.array([[0],
                                  [0],
                                  [1]])

    
    Transformation_matrix = np.vstack((np.hstack( (Rotation_matrix,  Translation_matrix)),np.array([0,0,0,1])  )    )
    return Transformation_matrix
    
def get_camera2world_transform():
    # using above two functions return camera coordinate frame in world coordinates
    camera2Torso = get_camera2torso_transform()
    torso2World = get_torso2world_transform()
    camera2World = torso2World @ camera2Torso
    
    return camera2World

def plot_coordinate_frames():
    # plot the three coordinate frames with x shown in red, y shown in green and z in blue. The frame should form a right-handed coordinate system
    fig = plt.figure(figsize=(10,8))
    ax = fig.add_subplot(111,projection='3d')

    ax.set_box_aspect([1,1,1])
    # Get the frames
    world = np.eye(4)
    torso2World = get_torso2world_transform()
    camera2World = get_camera2world_transform()

    # Create a list that has tuples 
    frames = [(world,'World'),(torso2World,'Torso'),(camera2World,'Camera')]

    # Loop on all the frames to plot them.
    for T,name in frames:
        # Get the origin of the new frame
        origin = T[:3,3]
        # Get the x direction of the new  frame
        x_axis = T[:3,0]
        # Get the y direction of the new frame
        y_axis = T[:3,1]
        # Get the z direction of the new frame
        z_axis = T[:3,2]
        ax.quiver(*origin,*x_axis,color='r',length=0.5, normalize = True)
        ax.quiver(*origin,*y_axis,color='g',length=0.5,normalize = True)
        ax.quiver(*origin,*z_axis,color='b',length=0.5,normalize = True)

        ax.text(*origin, name, color='black', fontsize=12, fontweight='bold')

  # Force ticks so you can count the distance
    ax.set_xticks(np.arange(0, 6, 1))
    ax.set_yticks(np.arange(0, 6, 1))
    ax.set_zticks(np.arange(0, 6, 1))

    ax.set_xlabel('X (World)'); ax.set_ylabel('Y (World)'); ax.set_zlabel('Z (World)')

    ax.set_proj_type('ortho')
    print(f"World Origin: {world[:3, 3]}")
    print(f"Torso Origin: {torso2World[:3, 3]}")
    print(f"Camera Origin: {camera2World[:3, 3]}")
    plt.show()


def transform_3d_points_world_to_3d_points_cam(points_3d_world):
    points_3d_world = np.asarray(points_3d_world, dtype=float)
    if points_3d_world.ndim != 2 or points_3d_world.shape[1] != 3:
        raise ValueError("Expected an N x 3 array of world coordinates.")
    # Use the transforms from 4.a to convert the 3d points in the world coordinate system to camera coordinate system
    points_homogenous = np.hstack((points_3d_world, np.ones((points_3d_world.shape[0],1)  )))
    K_Camera2world = get_camera2world_transform()
    K_World2camera = np.linalg.inv(K_Camera2world)
    transformed_points = K_World2camera @ points_homogenous.T
    transformed_points = transformed_points.T
    transformed_points = transformed_points / transformed_points[:,3:4]
        
    transformed_points = transformed_points[:,:3]  # Remove the last dimension to give 3d coordinates
    return transformed_points


def _load_correspondences(data_dir, suffix):
    directory = Path(data_dir) if data_dir is not None else DATA_DIR
    exercise = "4c" if suffix == "noiseless" else "4d"
    world = np.genfromtxt(directory / f"{exercise}_world_points_{suffix}.csv",
                          delimiter=",", skip_header=1)
    image = np.genfromtxt(directory / f"{exercise}_image_points_{suffix}.csv",
                          delimiter=",", skip_header=1)
    points = transform_3d_points_world_to_3d_points_cam(world)
    homogeneous_image = np.column_stack((image, np.ones(len(image))))
    return points, homogeneous_image * points[:, 2:3]


def estimate_intrinsic_matrix_noiseless(data_dir=None):
    """Solve the original three-correspondence noiseless system."""
    points, image = _load_correspondences(data_dir, "noiseless")
    return np.linalg.solve(points, image).T


def estimate_intrinsic_matrix_noisy(data_dir=None):
    """Fit the original unconstrained calibration model using least squares."""
    points, image = _load_correspondences(data_dir, "noisy")
    matrix_transpose, _, _, _ = np.linalg.lstsq(points, image, rcond=None)
    return matrix_transpose.T
