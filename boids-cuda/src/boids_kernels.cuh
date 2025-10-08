#pragma once
#include <cuda_runtime.h>
#include <math.h>

constexpr int N = 20000;
constexpr float WORLD_SIZE = 150.0f;
constexpr float CELL_SIZE = 4.0f;
constexpr int GRID_RES = static_cast<int>(WORLD_SIZE / CELL_SIZE);
constexpr float MAX_SPEED = 5.0f;
constexpr float SEPARATION_DISTANCE = 3.0f;
constexpr float ALIGNMENT_DISTANCE = 8.0f;
constexpr float COHESION_DISTANCE = 12.0f;

struct Boid {
    float3 position;
    float3 velocity;
    float speed;
    int grid_cell;
};

__device__ __forceinline__
float3 operator+(float3 a, float3 b) { return make_float3(a.x+b.x, a.y+b.y, a.z+b.z); }

__device__ __forceinline__
float3 operator-(float3 a, float3 b) { return make_float3(a.x-b.x, a.y-b.y, a.z-b.z); }

__device__ __forceinline__
float3 operator*(float3 a, float s) { return make_float3(a.x*s, a.y*s, a.z*s); }

__device__ __forceinline__
float3 operator*(float s, float3 a) { return make_float3(s*a.x, s*a.y, s*a.z); }

__device__ __forceinline__
float dot(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }

__device__ __forceinline__
float length(float3 v) { return sqrtf(dot(v, v)); }

__device__ __forceinline__
float3 normalize(float3 v) {
    float len = length(v);
    return (len > 0) ? v * (1.0f / len) : make_float3(0, 0, 0);
}

// Spatial hash for 2D grid
__device__ __forceinline__
int hashFunction(int x, int y) {
    return (y * 73856093) ^ (x * 19349663);
}

// Clamp to grid and hash position
__device__ __forceinline__
int computeGridCell(float x, float y) {
    int gx = min(max(static_cast<int>(x / CELL_SIZE), 0), GRID_RES - 1);
    int gy = min(max(static_cast<int>(y / CELL_SIZE), 0), GRID_RES - 1);
    return hashFunction(gx, gy) % (GRID_RES * GRID_RES);
}

__global__ void computeGridCells(Boid* boids, int* grid_indices, int* grid_starts, int* grid_ends) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    int cell = computeGridCell(boids[idx].position.x, boids[idx].position.y);
    boids[idx].grid_cell = cell;
    grid_indices[idx] = idx;
    if (idx < GRID_RES * GRID_RES) {
        grid_starts[idx] = INT_MAX;
        grid_ends[idx] = -1;
    }
}

__global__ void buildGridRanges(const Boid* boids, const int* grid_indices,
                               int* grid_starts, int* grid_ends) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int cell = boids[grid_indices[idx]].grid_cell;
    atomicMin(&grid_starts[cell], idx);
    atomicMax(&grid_ends[cell], idx);
}

__global__ void updateBoidsSpatial(Boid* boids, const int* grid_indices,
                                  const int* grid_starts, const int* grid_ends) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int my_idx = grid_indices[idx];
    if (my_idx >= N || my_idx < 0) return;

    Boid& boid = boids[my_idx];

    float3 pos = boid.position;
    float3 vel = boid.velocity;

    float3 separation = make_float3(0, 0, 0);
    float3 alignment = make_float3(0, 0, 0);
    float3 cohesion = make_float3(0, 0, 0);

    int sep_count = 0, ali_count = 0, coh_count = 0;

    // Search 3x3 neighboring grid cells
    int cell_x = static_cast<int>(pos.x / CELL_SIZE);
    int cell_y = static_cast<int>(pos.y / CELL_SIZE);

    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int nx = cell_x + dx;
            int ny = cell_y + dy;

            if (nx < 0 || ny < 0 || nx >= GRID_RES || ny >= GRID_RES) continue;

            int neighbor_cell = hashFunction(nx, ny) % (GRID_RES * GRID_RES);

            int start = grid_starts[neighbor_cell];
            int end = grid_ends[neighbor_cell];

            if (start > end || start >= N) continue;
            start = max(start, 0);
            end = min(end, N - 1);

            for (int i = start; i <= end && i < N; i++) {
                int other_idx = grid_indices[i];
                if (other_idx >= N || other_idx < 0 || other_idx == my_idx) continue;

                const Boid& other = boids[other_idx];
                float3 diff = pos - other.position;
                float distance = length(diff);

                if (distance > 0 && distance < SEPARATION_DISTANCE) {
                    float3 normalized_diff = normalize(diff);
                    separation = separation + normalized_diff;
                    sep_count++;
                }

                if (distance > 0 && distance < ALIGNMENT_DISTANCE) {
                    alignment = alignment + other.velocity;
                    ali_count++;
                }

                if (distance > 0 && distance < COHESION_DISTANCE) {
                    cohesion = cohesion + other.position;
                    coh_count++;
                }
            }
        }
    }

    if (sep_count > 0) {
        separation = normalize(separation) * 1.5f;
        vel = vel + separation;
    }

    if (ali_count > 0) {
        alignment = (alignment * (1.0f / static_cast<float>(ali_count)));
        alignment = normalize(alignment) * 0.8f;
        vel = vel + (alignment - vel) * 0.3f;
    }

    if (coh_count > 0) {
        cohesion = (cohesion * (1.0f / static_cast<float>(coh_count))) - pos;
        cohesion = normalize(cohesion) * 0.5f;
        vel = vel + cohesion;
    }

    float speed = length(vel);
    if (speed > MAX_SPEED) {
        vel = normalize(vel) * MAX_SPEED;
        speed = MAX_SPEED;
    }

    pos = pos + vel * 0.016f;  // 60 FPS timestep

    if (pos.x < 0) pos.x += WORLD_SIZE;
    if (pos.x >= WORLD_SIZE) pos.x -= WORLD_SIZE;
    if (pos.y < 0) pos.y += WORLD_SIZE;
    if (pos.y >= WORLD_SIZE) pos.y -= WORLD_SIZE;
    boid.position = pos;
    boid.velocity = vel;
    boid.speed = speed;
}

// Fallback update without spatial grid
__global__ void updateBoidsSimple(Boid* boids) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    Boid& boid = boids[idx];
    float3 pos = boid.position;
    float3 vel = boid.velocity;
    // Xorshift-like noise for motion diversity
    unsigned int seed = idx * 123456789u;
    seed = (seed ^ 61u) ^ (seed >> 16);
    seed = seed + (seed << 3);
    seed = seed ^ (seed >> 4);
    seed = seed * 0x27d4eb2du;
    seed = seed ^ (seed >> 15);

    float random1 = (seed % 1000) / 1000.0f - 0.5f;
    float random2 = ((seed / 1000) % 1000) / 1000.0f - 0.5f;

    vel.x += random1 * 0.1f;
    vel.y += random2 * 0.1f;

    float speed = length(vel);
    if (speed > MAX_SPEED) {
        vel = normalize(vel) * MAX_SPEED;
        speed = MAX_SPEED;
    }

    pos = pos + vel * 0.016f;
    if (pos.x < 0) pos.x += WORLD_SIZE;
    if (pos.x >= WORLD_SIZE) pos.x -= WORLD_SIZE;
    if (pos.y < 0) pos.y += WORLD_SIZE;
    if (pos.y >= WORLD_SIZE) pos.y -= WORLD_SIZE;

    boid.position = pos;
    boid.velocity = vel;
    boid.speed = speed;
}
