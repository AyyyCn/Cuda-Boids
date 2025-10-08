cmake_minimum_required(VERSION 3.22)
project(boids-cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_ARCHITECTURES 75;86;89)

# Add compiler flags to avoid CUDA 12.9 compatibility issues
if(MSVC)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler \"/wd4819\"")
endif()

find_package(CUDAToolkit REQUIRED)   # crée CUDA::cudart
find_package(OpenGL REQUIRED)

include(FetchContent)

# GLM for math
FetchContent_Declare(
  glm
  GIT_REPOSITORY https://github.com/g-truc/glm.git
  GIT_TAG        0.9.9.8
)
FetchContent_MakeAvailable(glm)

# ---------- GLFW ----------------------------------------------------
FetchContent_Declare(
  glfw
  GIT_REPOSITORY https://github.com/glfw/glfw.git
  GIT_TAG        3.4
)
FetchContent_MakeAvailable(glfw)    # cible 'glfw'
# --------------------------------------------------------------------

# ---------- GLAD (loader OpenGL 1.x) --------------------------------
set(GLAD_PROFILE        "compatibility")
set(GLAD_GENERATOR      "c")
set(GLAD_API            "gl=4.6")
FetchContent_Declare(
  glad
  GIT_REPOSITORY https://github.com/Dav1dde/glad.git
  GIT_TAG        v0.1.36
)
FetchContent_MakeAvailable(glad)    # cible 'glad'
# --------------------------------------------------------------------

add_executable(boids-cuda src/main.cu src/boids_kernels.cuh src/boids_shaders.h)

target_include_directories(boids-cuda PRIVATE ${glm_SOURCE_DIR})
target_compile_definitions(boids-cuda PRIVATE GLM_ENABLE_EXPERIMENTAL)

target_link_libraries(boids-cuda PRIVATE
    glad
    glfw
    CUDA::cudart
    OpenGL::GL
)
if (WIN32)
  target_link_libraries(boids-cuda PRIVATE opengl32)
endif()
