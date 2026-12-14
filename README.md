# Camera Calibration and Geometry

A Python computer-vision exercise on pinhole projection, homogeneous coordinate transformations and intrinsic camera-parameter estimation.

## Methods

- Construct a camera intrinsic matrix from focal length, principal point and pixel-scale difference.
- Project 3D camera-frame points to 2D image coordinates via homogeneous depth division.
- Chain homogeneous transforms between world, torso and camera frames and transform coordinates into the camera frame.
- Estimate intrinsics from three noiseless 3D/2D correspondences by solving the linear system.
- Estimate an unconstrained intrinsic matrix from noisy correspondences using NumPy least squares.

The pinhole projection relation is

$$Z_c\begin{bmatrix}u\\v\\1\end{bmatrix}=K\begin{bmatrix}X_c\\Y_c\\Z_c\end{bmatrix}.$$

The estimation methods use known camera-frame depths to linearize this relation. The noisy estimator fits the full matrix instead of enforcing all physical pinhole constraints; independent calibration accuracy and distortion modeling are outside this exercise.

## Layout

| Path | Description |
| --- | --- |
| [camera_geometry.py](camera_geometry.py) | Reusable projection, transformation and calibration functions extracted from the notebook. |
| [Sheet01.ipynb](Sheet01.ipynb) | Original exercise explanations and examples, calling the reusable functions. |
| [4b_world_points.csv](4b_world_points.csv) | World points for coordinate transformation. |
| `4c_*_noiseless.csv` | Noiseless calibration correspondences. |
| `4d_*_noisy.csv` | Noisy calibration correspondences. |
| [Sheet01.pdf](Sheet01.pdf) | Original exercise specification. |
| [tests/](tests/) | Regression tests for projection, transforms and both estimators. |

## Setup

~~~bash
git clone https://github.com/youssefghazali80/Camera_Calibration_Geometry.git
cd Camera_Calibration_Geometry
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell (instead of source):
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab Sheet01.ipynb
~~~

Choose the environment's Python kernel and run the notebook cells in order. Or import the numerical functions directly from a Python script:

~~~python
from camera_geometry import estimate_intrinsic_matrix_noiseless, estimate_intrinsic_matrix_noisy

print(estimate_intrinsic_matrix_noiseless())
print(estimate_intrinsic_matrix_noisy())
~~~

The estimators resolve their default CSV inputs relative to the module, so calling them is independent of the working directory when the module is importable. To run regression checks from the repository root:

~~~bash
python -m unittest discover -s tests -v
~~~

The code uses NumPy and Matplotlib rather than high-level camera calibration libraries. It is an educational example using supplied correspondences, not a complete calibration pipeline for arbitrary cameras or data.
