# CUDA Boids (C++/CUDA)

Small experiment: boids (flocking) on GPU using CUDA and C++.

## Build (Windows)

```powershell
cd C:\Users\damdo\CudaBoids
cmake -S boids-cuda -B boids-cuda\build -G "Visual Studio 17 2022" -A x64
cmake --build boids-cuda\build --config Release -j
```

## Run

```powershell
boids-cuda\build\Release\boids-cuda.exe
```

Deps (auto-fetched): GLFW, GLM, GLAD. Required: CUDA Toolkit, Visual Studio C++.
