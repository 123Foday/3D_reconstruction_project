#version 430

out vec4 color;

void main(void)
{
    // Simple depth-based greenish gradient for the reconstructed cloud
    float d = gl_FragCoord.z;              // 0 (near) .. 1 (far), non-linear
    float g = mix(0.9, 0.3, d);            // brighter green when closer
    color = vec4(0.1, g, 0.3, 1.0);
}
