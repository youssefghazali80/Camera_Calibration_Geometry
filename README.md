# Camera-Calibration-Geometry

A Python-based implementation of a 3D-to-2D projection pipeline and intrinsic camera parameter estimation. This project demonstrates the mathematical foundations of computer vision, bridging the gap between world coordinates, robotic frames, and camera-space imagery.

## 🚀 Overview

This repository provides a robust framework for:
1. **Coordinate Frame Transformations**: Mapping points between World, Robot (Torso), and Camera frames using 4x4 Homogeneous Transformation Matrices.
2. **3D-to-2D Projection**: Simulating a pinhole camera model to project 3D points onto a 2D image plane.
3. **Intrinsic Matrix Estimation**: Recovering the camera calibration matrix ($K$) from point correspondences using the **Least Squares** method.

## 🛠 Features

- **Transformation Logic**: Handles translations and rotations between frames (e.g., Camera mounted on a mobile robot).
- **Mathematical Rigor**: Implements perspective division and homogeneous normalization from scratch without relying on high-level libraries like OpenCV.
- **Noise Robustness**: Utilizes `numpy.linalg.lstsq` to estimate intrinsic parameters accurately even when sensor data is noisy.
- **Visualization**: 3D coordinate frame plotting using Matplotlib to verify spatial relationships.

## 📐 Mathematical Approach

The project solves the camera projection equation:

$$Z_c \cdot \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = K \cdot \begin{bmatrix} X_c \\ Y_c \\ Z_c \end{bmatrix}$$

Where:
- $(X_c, Y_c, Z_c)$ are 3D coordinates in the camera frame.
- $K$ is the $3 \times 3$ Intrinsic Matrix containing focal length ($f$) and principal point ($c_x, c_y$).
- $Z_c$ is the depth, used to linearize the system for estimation.

## 💻 Usage

```python
import numpy as np

# Load data and estimate the Intrinsic Matrix K
# The function utilizes depth-scaling to linearize the projective geometry
K_estimated = estimate_intrinsic_matrix_noiseless()

print("Estimated Intrinsic Matrix (K):")
print(K_estimated)
