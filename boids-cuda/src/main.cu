// Professional CUDA Boids Simulation
#define GLFW_INCLUDE_NONE
#include <glad/glad.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <algorithm>
#include "boids_kernels.cuh"
#include "boids_shaders.h"

// GPU selection hints
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}

// Error checking macro
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

// Global variables for OpenGL and CUDA
static GLuint VAO = 0, VBO = 0, colorVBO = 0, sizeVBO = 0, alphaVBO = 0;
static GLuint shaderProgram = 0;
static cudaGraphicsResource* cuda_vbo_resource = nullptr;
static cudaGraphicsResource* cuda_color_resource = nullptr;
static cudaGraphicsResource* cuda_size_resource = nullptr;
static cudaGraphicsResource* cuda_alpha_resource = nullptr;
static Boid* d_boids = nullptr;
static float3* d_colors = nullptr;
static float* d_sizes = nullptr;
static float* d_alphas = nullptr;

// Camera and view variables
static glm::vec3 cameraPos = glm::vec3(75.0f, 75.0f, 100.0f);
static glm::vec3 cameraFront = glm::vec3(0.0f, 0.0f, -1.0f);
static glm::vec3 cameraUp = glm::vec3(0.0f, 1.0f, 0.0f);
static float cameraYaw = -90.0f;
static float cameraPitch = 0.0f;
static float cameraSpeed = 50.0f;
static bool firstMouse = true;
static double lastX = 400, lastY = 300;

// Timing
static float deltaTime = 0.0f;
static float lastFrame = 0.0f;

// Initialize boids with better distribution
void initBoids() {
    std::vector<Boid> h_boids(N);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> pos_dist(0.0f, WORLD_SIZE);
    std::uniform_real_distribution<float> vel_dist(-2.0f, 2.0f);

    for (int i = 0; i < N; i++) {
        // Create clusters for better visual effect
        float cluster_x = WORLD_SIZE * 0.3f + (i % 5) * WORLD_SIZE * 0.1f;
        float cluster_y = WORLD_SIZE * 0.3f + (i / 5) * WORLD_SIZE * 0.1f;

        h_boids[i].position = make_float3(
            cluster_x + pos_dist(gen) * 20.0f - 10.0f,
            cluster_y + pos_dist(gen) * 20.0f - 10.0f,
            0.0f
        );
        h_boids[i].velocity = make_float3(vel_dist(gen), vel_dist(gen), 0.0f);
        h_boids[i].speed = sqrtf(h_boids[i].velocity.x * h_boids[i].velocity.x +
                                 h_boids[i].velocity.y * h_boids[i].velocity.y);
        h_boids[i].grid_cell = 0;
    }

    CUDA_CHECK(cudaMemcpy(d_boids, h_boids.data(), N * sizeof(Boid), cudaMemcpyHostToDevice));
}

// Calculate colors based on speed and other factors
__global__ void calculateVisuals(Boid* boids, float3* colors, float* sizes, float* alphas) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float speed = boids[idx].speed;
    float normalized_speed = fminf(speed / MAX_SPEED, 1.0f);

    // Beautiful color gradient: deep blue -> cyan -> green -> yellow -> orange -> red
    float3 color;
    if (normalized_speed < 0.2f) {
        float t = normalized_speed / 0.2f;
        color.x = 0.0f;
        color.y = t * 0.3f;
        color.z = 0.5f + t * 0.5f;
    } else if (normalized_speed < 0.4f) {
        float t = (normalized_speed - 0.2f) / 0.2f;
        color.x = 0.0f;
        color.y = 0.3f + t * 0.7f;
        color.z = 1.0f - t * 0.3f;
    } else if (normalized_speed < 0.6f) {
        float t = (normalized_speed - 0.4f) / 0.2f;
        color.x = t * 0.3f;
        color.y = 1.0f - t * 0.2f;
        color.z = 0.7f - t * 0.7f;
    } else if (normalized_speed < 0.8f) {
        float t = (normalized_speed - 0.6f) / 0.2f;
        color.x = 0.3f + t * 0.7f;
        color.y = 0.8f - t * 0.4f;
        color.z = 0.0f;
    } else {
        float t = (normalized_speed - 0.8f) / 0.2f;
        color.x = 1.0f;
        color.y = 0.4f - t * 0.4f;
        color.z = 0.0f;
    }

    colors[idx] = color;

    // Size based on speed (faster = larger)
    sizes[idx] = 3.0f + normalized_speed * 2.0f;

    // Alpha based on speed (faster = more opaque)
    alphas[idx] = 0.6f + normalized_speed * 0.4f;
}

// Setup modern OpenGL
void setupOpenGL(GLFWwindow* window) {
    // Create VAO and VBOs
    glGenVertexArrays(1, &VAO);
    glGenBuffers(1, &VBO);
    glGenBuffers(1, &colorVBO);
    glGenBuffers(1, &sizeVBO);
    glGenBuffers(1, &alphaVBO);

    glBindVertexArray(VAO);

    // Position VBO
    glBindBuffer(GL_ARRAY_BUFFER, VBO);
    glBufferData(GL_ARRAY_BUFFER, N * sizeof(float3), nullptr, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);

    // Color VBO
    glBindBuffer(GL_ARRAY_BUFFER, colorVBO);
    glBufferData(GL_ARRAY_BUFFER, N * sizeof(float3), nullptr, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(1);

    // Size VBO
    glBindBuffer(GL_ARRAY_BUFFER, sizeVBO);
    glBufferData(GL_ARRAY_BUFFER, N * sizeof(float), nullptr, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(2);

    // Alpha VBO
    glBindBuffer(GL_ARRAY_BUFFER, alphaVBO);
    glBufferData(GL_ARRAY_BUFFER, N * sizeof(float), nullptr, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(3);

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);

    // Register with CUDA
    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&cuda_vbo_resource, VBO, cudaGraphicsMapFlagsWriteDiscard));
    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&cuda_color_resource, colorVBO, cudaGraphicsMapFlagsWriteDiscard));
    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&cuda_size_resource, sizeVBO, cudaGraphicsMapFlagsWriteDiscard));
    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&cuda_alpha_resource, alphaVBO, cudaGraphicsMapFlagsWriteDiscard));

    // Create shader program
    shaderProgram = createShaderProgram();

    // Enable blending for transparency
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    // Enable point sprites
    glEnable(GL_PROGRAM_POINT_SIZE);
}

// Mouse callback for camera control
void mouseCallback(GLFWwindow* window, double xpos, double ypos) {
    if (firstMouse) {
        lastX = xpos;
        lastY = ypos;
        firstMouse = false;
    }

    float xoffset = xpos - lastX;
    float yoffset = lastY - ypos;
    lastX = xpos;
    lastY = ypos;

    float sensitivity = 0.1f;
    xoffset *= sensitivity;
    yoffset *= sensitivity;

    cameraYaw += xoffset;
    cameraPitch += yoffset;

    if (cameraPitch > 89.0f) cameraPitch = 89.0f;
    if (cameraPitch < -89.0f) cameraPitch = -89.0f;

    glm::vec3 front;
    front.x = cos(glm::radians(cameraYaw)) * cos(glm::radians(cameraPitch));
    front.y = sin(glm::radians(cameraPitch));
    front.z = sin(glm::radians(cameraYaw)) * cos(glm::radians(cameraPitch));
    cameraFront = glm::normalize(front);
}

// Process keyboard input
void processInput(GLFWwindow* window) {
    float cameraSpeedAdj = cameraSpeed * deltaTime;

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
        cameraPos += cameraSpeedAdj * cameraFront;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
        cameraPos -= cameraSpeedAdj * cameraFront;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
        cameraPos -= glm::normalize(glm::cross(cameraFront, cameraUp)) * cameraSpeedAdj;
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
        cameraPos += glm::normalize(glm::cross(cameraFront, cameraUp)) * cameraSpeedAdj;
    if (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS)
        cameraPos += cameraSpeedAdj * cameraUp;
    if (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS)
        cameraPos -= cameraSpeedAdj * cameraUp;
}

// Update and render frame
void updateAndRender() {
    // Calculate delta time
    float currentFrame = glfwGetTime();
    deltaTime = currentFrame - lastFrame;
    lastFrame = currentFrame;

    // Process input
    processInput(glfwGetCurrentContext());

    // Run CUDA kernels
    dim3 block(256);
    dim3 grid((N + block.x - 1) / block.x);

    // Use simple approach for now (spatial grid needs debugging)
    updateBoidsSimple<<<grid, block>>>(d_boids);
    calculateVisuals<<<grid, block>>>(d_boids, d_colors, d_sizes, d_alphas);

    CUDA_CHECK(cudaDeviceSynchronize());

    // Map and copy data to OpenGL buffers
    CUDA_CHECK(cudaGraphicsMapResources(1, &cuda_vbo_resource, 0));
    CUDA_CHECK(cudaGraphicsMapResources(1, &cuda_color_resource, 0));
    CUDA_CHECK(cudaGraphicsMapResources(1, &cuda_size_resource, 0));
    CUDA_CHECK(cudaGraphicsMapResources(1, &cuda_alpha_resource, 0));

    size_t num_bytes;
    float3* d_vbo_ptr;
    float3* d_color_ptr;
    float* d_size_ptr;
    float* d_alpha_ptr;

    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)&d_vbo_ptr, &num_bytes, cuda_vbo_resource));
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)&d_color_ptr, &num_bytes, cuda_color_resource));
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)&d_size_ptr, &num_bytes, cuda_size_resource));
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)&d_alpha_ptr, &num_bytes, cuda_alpha_resource));

    CUDA_CHECK(cudaMemcpy(d_vbo_ptr, d_boids, N * sizeof(float3), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(d_color_ptr, d_colors, N * sizeof(float3), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(d_size_ptr, d_sizes, N * sizeof(float), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(d_alpha_ptr, d_alphas, N * sizeof(float), cudaMemcpyDeviceToDevice));

    CUDA_CHECK(cudaGraphicsUnmapResources(1, &cuda_vbo_resource, 0));
    CUDA_CHECK(cudaGraphicsUnmapResources(1, &cuda_color_resource, 0));
    CUDA_CHECK(cudaGraphicsUnmapResources(1, &cuda_size_resource, 0));
    CUDA_CHECK(cudaGraphicsUnmapResources(1, &cuda_alpha_resource, 0));

    // Clear and render
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glClearColor(0.02f, 0.02f, 0.05f, 1.0f);

    // Set up matrices
    glm::mat4 projection = glm::perspective(glm::radians(45.0f), 800.0f / 600.0f, 0.1f, 1000.0f);
    glm::mat4 view = glm::lookAt(cameraPos, cameraPos + cameraFront, cameraUp);
    glm::mat4 model = glm::mat4(1.0f);

    glUseProgram(shaderProgram);
    glUniformMatrix4fv(glGetUniformLocation(shaderProgram, "projection"), 1, GL_FALSE, glm::value_ptr(projection));
    glUniformMatrix4fv(glGetUniformLocation(shaderProgram, "view"), 1, GL_FALSE, glm::value_ptr(view));
    glUniformMatrix4fv(glGetUniformLocation(shaderProgram, "model"), 1, GL_FALSE, glm::value_ptr(model));
    glUniform1f(glGetUniformLocation(shaderProgram, "time"), currentFrame);
    glUniform1i(glGetUniformLocation(shaderProgram, "useGlowEffect"), GL_TRUE);

    // Render boids
    glBindVertexArray(VAO);
    glDrawArrays(GL_POINTS, 0, N);
    glBindVertexArray(0);

    // Cleanup
    glUseProgram(0);
}

int main() {
    // Initialize GLFW
    if (!glfwInit()) {
        fprintf(stderr, "Failed to initialize GLFW\n");
        return -1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(1200, 900, "Professional CUDA Boids", nullptr, nullptr);
    if (!window) {
        fprintf(stderr, "Failed to create window\n");
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);
    glfwSetFramebufferSizeCallback(window, [](GLFWwindow* window, int width, int height) {
        glViewport(0, 0, width, height);
    });
    glfwSetCursorPosCallback(window, mouseCallback);

    // Capture mouse
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    // Initialize GLAD
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        fprintf(stderr, "Failed to initialize GLAD\n");
        return -1;
    }

    // Initialize CUDA
    CUDA_CHECK(cudaGLSetGLDevice(0));

    // Allocate GPU memory
    CUDA_CHECK(cudaMalloc(&d_boids, N * sizeof(Boid)));
    CUDA_CHECK(cudaMalloc(&d_colors, N * sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d_sizes, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_alphas, N * sizeof(float)));

    // Note: Spatial grid arrays would be allocated here if needed
    // int* d_grid_indices, *d_grid_starts, *d_grid_ends;
    // CUDA_CHECK(cudaMalloc(&d_grid_indices, N * sizeof(int)));
    // CUDA_CHECK(cudaMalloc(&d_grid_starts, GRID_RES * GRID_RES * sizeof(int)));
    // CUDA_CHECK(cudaMalloc(&d_grid_ends, GRID_RES * GRID_RES * sizeof(int)));

    // Setup OpenGL
    setupOpenGL(window);
    initBoids();

    printf("Professional CUDA Boids Simulation\n");
    printf("Controls: WASD to move, Mouse to look around\n");
    printf("Press ESC to exit\n");

    // Main render loop
    while (!glfwWindowShouldClose(window)) {
        updateAndRender();

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    // Cleanup
    if (cuda_vbo_resource) cudaGraphicsUnregisterResource(cuda_vbo_resource);
    if (cuda_color_resource) cudaGraphicsUnregisterResource(cuda_color_resource);
    if (cuda_size_resource) cudaGraphicsUnregisterResource(cuda_size_resource);
    if (cuda_alpha_resource) cudaGraphicsUnregisterResource(cuda_alpha_resource);

    cudaFree(d_boids);
    cudaFree(d_colors);
    cudaFree(d_sizes);
    cudaFree(d_alphas);

    // Note: Spatial grid cleanup would go here if implemented
    // cudaFree(d_grid_indices);
    // cudaFree(d_grid_starts);
    // cudaFree(d_grid_ends);

    glDeleteVertexArrays(1, &VAO);
    glDeleteBuffers(1, &VBO);
    glDeleteBuffers(1, &colorVBO);
    glDeleteBuffers(1, &sizeVBO);
    glDeleteBuffers(1, &alphaVBO);
    glDeleteProgram(shaderProgram);

    glfwTerminate();
    return 0;
}