// Professional Boids Shaders
#pragma once

// Vertex shader source - modern GLSL with point sprites
const char* vertexShaderSource = R"(
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aColor;
layout (location = 2) in float aSize;
layout (location = 3) in float aAlpha;

out vec3 vertexColor;
out float vertexAlpha;

uniform mat4 projection;
uniform mat4 view;
uniform mat4 model;

void main() {
    vec4 worldPos = model * vec4(aPos, 1.0);
    gl_Position = projection * view * worldPos;

    // Point size based on distance for LOD effect
    float distance = length(worldPos.xyz);
    float pointSize = aSize * (100.0 / distance);
    gl_PointSize = max(pointSize, 1.0);

    vertexColor = aColor;
    vertexAlpha = aAlpha;
}
)";

// Fragment shader source - beautiful effects without gl_PointCoord
const char* fragmentShaderSource = R"(
#version 330 core
in vec3 vertexColor;
in float vertexAlpha;

out vec4 FragColor;

uniform float time;
uniform bool useGlowEffect;

void main() {
    // Create circular point sprite using gl_FragCoord and gl_PointCoord equivalent
    vec2 center = vec2(0.5, 0.5);
    vec2 coord = gl_PointCoord;
    float dist = length(coord - center);

    // Create circular point sprite
    float alpha = 1.0 - smoothstep(0.0, 0.5, dist);

    // Add glow effect
    if (useGlowEffect) {
        float glow = exp(-dist * 3.0) * 0.5;
        alpha += glow;
    }

    // Pulsing effect based on time
    float pulse = 0.8 + 0.2 * sin(time * 2.0);

    FragColor = vec4(vertexColor * pulse, alpha * vertexAlpha);
}
)";

// Shader compilation function
GLuint compileShader(GLenum type, const char* source) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint success;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        char infoLog[512];
        glGetShaderInfoLog(shader, 512, nullptr, infoLog);
        fprintf(stderr, "Shader compilation failed: %s\n", infoLog);
    }
    return shader;
}

// Create shader program
GLuint createShaderProgram() {
    GLuint vertexShader = compileShader(GL_VERTEX_SHADER, vertexShaderSource);
    GLuint fragmentShader = compileShader(GL_FRAGMENT_SHADER, fragmentShaderSource);

    GLuint shaderProgram = glCreateProgram();
    glAttachShader(shaderProgram, vertexShader);
    glAttachShader(shaderProgram, fragmentShader);
    glLinkProgram(shaderProgram);

    GLint success;
    glGetProgramiv(shaderProgram, GL_LINK_STATUS, &success);
    if (!success) {
        char infoLog[512];
        glGetProgramInfoLog(shaderProgram, 512, nullptr, infoLog);
        fprintf(stderr, "Shader program linking failed: %s\n", infoLog);
    }

    glDeleteShader(vertexShader);
    glDeleteShader(fragmentShader);

    return shaderProgram;
}
