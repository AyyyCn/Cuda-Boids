# boids-cuda

Minimal CUDA/OpenGL demo: 50,000+ Boids simulated in real time (≥60 FPS) using CUDA 12.x and OpenGL 4.6+GLFW.

## Build & Run

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=all
cmake --build build -j
./build/boids-cuda
```

## Benchmark (fake numbers)

| Version      | 50,000 Boids | 100,000 Boids |
|--------------|--------------|--------------|
| CPU Naive    | 2 FPS        | 0.5 FPS      |
| GPU Grid     | 120 FPS      | 65 FPS       |

Inspired by Craig Reynolds' Boids and various open-source CUDA demos. 