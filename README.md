# 3D Reconstruction (SfM Demo)

A C++ application that reconstructs a **sparse 3D point cloud** from two images using Structure-from-Motion (SfM) and renders it in real time with OpenGL.

## Overview

The pipeline performs:

1. **Feature detection** — ORB (up to 5000 features)
2. **Feature matching** — Brute-force Hamming
3. **Essential matrix** — RANSAC-based estimation
4. **Pose recovery** — Relative camera motion
5. **Triangulation** — 3D points from inlier matches
6. **Visualization** — Interactive OpenGL point cloud viewer

## Requirements

- **C++17** (or compatible compiler)
- **OpenCV 4.x** (core, imgcodecs, features2d, calib3d)
- **GLEW**
- **GLFW 3**
- **Windows** (Visual Studio 2022+ recommended, x64)

## Building

1. Build OpenCV 4.x for your platform and ensure headers/libs are in your include/lib paths.
2. Ensure GLEW and GLFW are available (e.g., via vcpkg or local install).
3. Open `3D_reconstruction_project.slnx` in Visual Studio.
4. Build in **x64 | Debug** or **Release**.

## Input Images

Place two images in the `data` folder (relative to the working directory):

- `data/img1.jpg`
- `data/img2.jpg`

Both images should show overlapping views of the same scene with sufficient texture and overlap (e.g., two photos from different angles of an object or room).

## Controls

| Key / Input        | Action                                |
|--------------------|----------------------------------------|
| **Arrow keys**     | Rotate camera (yaw / pitch)            |
| **Mouse drag**     | Orbit camera                           |
| **Page Up / Down** | Zoom in / out                          |
| **`[` / `]`**      | Decrease / increase point size         |
| **Space**          | Toggle auto-orbit on/off               |
| **R**              | Reset view to default                  |
| **Q**              | Toggle dark / light background         |
| **S**              | Save point cloud to `pointcloud.ply`   |

## Output

- **Point cloud PLY** — Press **S** to save the current reconstruction to `pointcloud.ply` (ASCII PLY format with x, y, z per vertex). Open in MeshLab, CloudCompare, or similar tools.

## Project Layout

```
3D_reconstruction_project/
├── 3D_reconstruction_project/
│   ├── main.cpp           # Application entry, SfM, rendering, input
│   └── shaders/
│       ├── vertShader.glsl
│       └── fragShader.glsl
├── data/
│   ├── img1.jpg
│   └── img2.jpg
├── 3D_reconstruction_project.vcxproj
└── README.md
```

## Technical Notes

- Camera intrinsics use a simple pinhole model with focal length `max(width, height)` and principal point at the image center.
- Points are normalized to roughly fit in `[-1, 1]` before rendering.
- The number of visible dots can be fewer than the number of reconstructed points because many points project onto the same screen pixels.

## License

Use as you wish for learning and experimentation.
