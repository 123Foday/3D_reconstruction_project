#version 430

layout (location = 0) in vec3 position;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_pointSize;

void main(void)
{
    gl_Position = u_proj * u_view * vec4(position, 1.0);
    gl_PointSize = u_pointSize;
}