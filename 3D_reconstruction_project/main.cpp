#include <GLEW/include/GL/glew.h>
#include <GLFW/include/GLFW/glfw3.h>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/calib3d.hpp>

#include <cstdio>
#include <fstream>
#include <string>
#include <iostream>
#include <vector>
#include <cmath>

using std::cout;
using std::endl;
using std::ifstream;
using std::string;
using std::vector;

// -----------------------------------------------------------------------------
// Global OpenGL state
// -----------------------------------------------------------------------------

GLuint renderingProgram = 0;
GLuint vao = 0;
GLuint vbo = 0;
GLsizei numPoints = 0;

// Simple camera parameters
float g_camDistance = 3.0f;
const float g_fovY = 45.0f * 3.1415926535f / 180.0f;
float g_camOrbitSpeed = 0.8f; // radians per second for auto-orbit
float g_yaw = 0.0f;           // camera yaw around Y axis
float g_pitch = 0.0f;         // camera pitch around X axis
bool  g_autoOrbit = true;     // whether camera automatically orbits
float g_pointSize = 14.0f;    // point size in pixels

// Keyboard toggle edge-detection helpers
bool g_spacePrev = false;
bool g_rPrev = false;
bool g_qPrev = false;
bool g_sPrev = false;

// Mouse orbit
bool g_mouseDown = false;
double g_lastMouseX = 0.0;
double g_lastMouseY = 0.0;
const float g_mouseSensitivity = 0.005f;

// Background and export
bool g_darkBackground = true;
vector<cv::Point3f> g_pointCloud;  // stored for PLY export

// -----------------------------------------------------------------------------
// Utility: read shader source from file
// -----------------------------------------------------------------------------

string readShaderSource(const char* filePath) {
    string content;
    ifstream fileStream(filePath, std::ios::in);
    if (!fileStream.is_open()) {
        cout << "Failed to open shader file: " << filePath << endl;
        return content;
    }

    string line;
    while (std::getline(fileStream, line)) {
        content.append(line + "\n");
    }
    fileStream.close();
    return content;
}

// -----------------------------------------------------------------------------
// OpenGL: create shader program for point cloud rendering
// -----------------------------------------------------------------------------

GLuint createShaderProgram() {
    string vertShaderStr = readShaderSource("shaders/vertShader.glsl");
    string fragShaderStr = readShaderSource("shaders/fragShader.glsl");

    const char* vertShaderSrc = vertShaderStr.c_str();
    const char* fragShaderSrc = fragShaderStr.c_str();

    GLuint vShader = glCreateShader(GL_VERTEX_SHADER);
    GLuint fShader = glCreateShader(GL_FRAGMENT_SHADER);

    glShaderSource(vShader, 1, &vertShaderSrc, nullptr);
    glShaderSource(fShader, 1, &fragShaderSrc, nullptr);

    glCompileShader(vShader);
    glCompileShader(fShader);

    // (Minimal error checking – for production, query compile & link logs.)

    GLuint program = glCreateProgram();
    glAttachShader(program, vShader);
    glAttachShader(program, fShader);
    glLinkProgram(program);

    glDeleteShader(vShader);
    glDeleteShader(fShader);

    return program;
}

// -----------------------------------------------------------------------------
// Math helpers: build simple view & projection matrices (column-major)
// -----------------------------------------------------------------------------

void makeIdentity(float m[16]) {
    for (int i = 0; i < 16; ++i) m[i] = 0.0f;
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}

void makePerspective(float m[16], float fovy, float aspect, float zNear, float zFar) {
    float f = 1.0f / std::tan(fovy * 0.5f);
    for (int i = 0; i < 16; ++i) m[i] = 0.0f;

    m[0] = f / aspect;
    m[5] = f;
    m[10] = (zFar + zNear) / (zNear - zFar);
    m[11] = -1.0f;
    m[14] = (2.0f * zFar * zNear) / (zNear - zFar);
}

void makeTranslation(float m[16], float tx, float ty, float tz) {
    makeIdentity(m);
    m[12] = tx;
    m[13] = ty;
    m[14] = tz;
}

// Simple rotation around Y axis
void makeRotationY(float m[16], float angle) {
    makeIdentity(m);
    float c = std::cos(angle);
    float s = std::sin(angle);
    m[0] = c;
    m[2] = s;
    m[8] = -s;
    m[10] = c;
}

// Simple rotation around X axis
void makeRotationX(float m[16], float angle) {
    makeIdentity(m);
    float c = std::cos(angle);
    float s = std::sin(angle);
    m[5] = c;
    m[6] = -s;
    m[9] = s;
    m[10] = c;
}

// Column-major 4x4 matrix multiply: out = a * b
void multiplyMat4(const float a[16], const float b[16], float out[16]) {
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            out[col + row * 4] =
                a[0 + row * 4] * b[col + 0 * 4] +
                a[1 + row * 4] * b[col + 1 * 4] +
                a[2 + row * 4] * b[col + 2 * 4] +
                a[3 + row * 4] * b[col + 3 * 4];
        }
    }
}

// -----------------------------------------------------------------------------
// Input handling
// -----------------------------------------------------------------------------

void processInput(GLFWwindow* window, double deltaTime) {
    const float rotateSpeed = 1.5f;   // radians per second

    // Mouse drag orbit
    bool mouseNow = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
    double mx, my;
    glfwGetCursorPos(window, &mx, &my);
    if (mouseNow && g_mouseDown) {
        double dx = mx - g_lastMouseX;
        double dy = my - g_lastMouseY;
        g_yaw += static_cast<float>(dx) * g_mouseSensitivity;
        g_pitch -= static_cast<float>(dy) * g_mouseSensitivity;
        const float maxP = 1.3f;
        if (g_pitch > maxP) g_pitch = maxP;
        if (g_pitch < -maxP) g_pitch = -maxP;
        g_autoOrbit = false;
    }
    g_mouseDown = mouseNow;
    g_lastMouseX = mx;
    g_lastMouseY = my;
    const float zoomSpeed   = 2.0f;   // units per second
    const float minDist     = 0.5f;
    const float maxDist     = 10.0f;
    const float minPitch    = -1.3f;  // ~ -75 degrees
    const float maxPitch    = 1.3f;   // ~  75 degrees

    // Continuous keyboard controls
    if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS) {
        g_yaw -= rotateSpeed * static_cast<float>(deltaTime);
        g_autoOrbit = false;
    }
    if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) {
        g_yaw += rotateSpeed * static_cast<float>(deltaTime);
        g_autoOrbit = false;
    }
    if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) {
        g_pitch += rotateSpeed * static_cast<float>(deltaTime);
        if (g_pitch > maxPitch) g_pitch = maxPitch;
        g_autoOrbit = false;
    }
    if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) {
        g_pitch -= rotateSpeed * static_cast<float>(deltaTime);
        if (g_pitch < minPitch) g_pitch = minPitch;
        g_autoOrbit = false;
    }

    // Zoom with PageUp / PageDown
    if (glfwGetKey(window, GLFW_KEY_PAGE_UP) == GLFW_PRESS) {
        g_camDistance -= zoomSpeed * static_cast<float>(deltaTime);
        if (g_camDistance < minDist) g_camDistance = minDist;
    }
    if (glfwGetKey(window, GLFW_KEY_PAGE_DOWN) == GLFW_PRESS) {
        g_camDistance += zoomSpeed * static_cast<float>(deltaTime);
        if (g_camDistance > maxDist) g_camDistance = maxDist;
    }

    // Adjust point size with [ and ]
    if (glfwGetKey(window, GLFW_KEY_LEFT_BRACKET) == GLFW_PRESS) {
        g_pointSize -= 20.0f * static_cast<float>(deltaTime);
        if (g_pointSize < 2.0f) g_pointSize = 2.0f;
    }
    if (glfwGetKey(window, GLFW_KEY_RIGHT_BRACKET) == GLFW_PRESS) {
        g_pointSize += 20.0f * static_cast<float>(deltaTime);
        if (g_pointSize > 40.0f) g_pointSize = 40.0f;
    }

    // Toggle auto orbit on Space (edge triggered)
    bool spaceNow = (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS);
    if (spaceNow && !g_spacePrev) {
        g_autoOrbit = !g_autoOrbit;
    }
    g_spacePrev = spaceNow;

    // Reset view on R (edge triggered)
    bool rNow = (glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS);
    if (rNow && !g_rPrev) {
        g_yaw = 0.0f;
        g_pitch = 0.0f;
        g_camDistance = 3.0f;
        g_autoOrbit = true;
    }
    g_rPrev = rNow;

    // Toggle dark/light background on Q
    bool qNow = (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS);
    if (qNow && !g_qPrev) g_darkBackground = !g_darkBackground;
    g_qPrev = qNow;

    // Save point cloud to PLY on S
    bool sNow = (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS);
    if (sNow && !g_sPrev) {
        if (!g_pointCloud.empty())
            savePointCloudPLY("pointcloud.ply", g_pointCloud);
        else
            cout << "No point cloud to save." << endl;
    }
    g_sPrev = sNow;

    // If auto orbit is enabled, slowly spin around Y regardless of keys
    if (g_autoOrbit) {
        g_yaw += g_camOrbitSpeed * static_cast<float>(deltaTime);
    }
}

// -----------------------------------------------------------------------------
// SfM: load two images and reconstruct a sparse 3D point cloud
// -----------------------------------------------------------------------------

bool loadTwoImages(cv::Mat& img1, cv::Mat& img2) {
    // You should place two images as data/img1.jpg and data/img2.jpg
    string path1 = "data/img1.jpg";
    string path2 = "data/img2.jpg";

    img1 = cv::imread(path1, cv::IMREAD_GRAYSCALE);
    img2 = cv::imread(path2, cv::IMREAD_GRAYSCALE);

    if (img1.empty() || img2.empty()) {
        cout << "Failed to load images for reconstruction. "
             << "Expected at: " << path1 << " and " << path2 << endl;
        return false;
    }
    return true;
}

vector<cv::Point3f> reconstructFromTwoImages(const cv::Mat& img1, const cv::Mat& img2) {
    vector<cv::Point3f> points3D;

    // 1) Feature detection and description (ORB)
    cv::Ptr<cv::ORB> orb = cv::ORB::create(5000);
    vector<cv::KeyPoint> kpts1, kpts2;
    cv::Mat desc1, desc2;
    orb->detectAndCompute(img1, cv::noArray(), kpts1, desc1);
    orb->detectAndCompute(img2, cv::noArray(), kpts2, desc2);

    if (desc1.empty() || desc2.empty()) {
        cout << "No features detected for reconstruction." << endl;
        return points3D;
    }

    // 2) Match features (Brute force with Hamming distance)
    cv::BFMatcher matcher(cv::NORM_HAMMING, true);
    vector<cv::DMatch> matches;
    matcher.match(desc1, desc2, matches);

    if (matches.size() < 20) {
        cout << "Not enough matches: " << matches.size() << endl;
        return points3D;
    }

    // Sort matches by distance and keep best subset
    std::sort(matches.begin(), matches.end(),
              [](const cv::DMatch& a, const cv::DMatch& b) { return a.distance < b.distance; });
    const size_t maxMatches = 1000;
    if (matches.size() > maxMatches) {
        matches.resize(maxMatches);
    }

    vector<cv::Point2f> pts1, pts2;
    pts1.reserve(matches.size());
    pts2.reserve(matches.size());

    for (const auto& m : matches) {
        pts1.push_back(kpts1[m.queryIdx].pt);
        pts2.push_back(kpts2[m.trainIdx].pt);
    }

    // 3) Camera intrinsics (simple pinhole model, approximate focal)
    double f = static_cast<double>(std::max(img1.cols, img1.rows));
    cv::Point2d pp(img1.cols * 0.5, img1.rows * 0.5);
    cv::Mat K = (cv::Mat_<double>(3, 3) <<
        f, 0, pp.x,
        0, f, pp.y,
        0, 0, 1);

    // 4) Estimate essential matrix and recover relative pose
    cv::Mat mask;
    cv::Mat E = cv::findEssentialMat(pts1, pts2, K, cv::RANSAC, 0.999, 5.0, mask);
    if (E.empty()) {
        cout << "Failed to estimate essential matrix." << endl;
        return points3D;
    }

    cv::Mat R, t;
    int inliers = cv::recoverPose(E, pts1, pts2, K, R, t, mask);
    cout << "Inliers after pose recovery: " << inliers << endl;
    if (inliers < 5) {
        cout << "Not enough inliers after pose recovery: " << inliers << endl;
        return points3D;
    }

    // 5) Triangulate points
    cv::Mat P0 = K * cv::Mat::eye(3, 4, CV_64F);
    cv::Mat Rt;
    cv::hconcat(R, t, Rt);
    cv::Mat P1 = K * Rt;

    vector<cv::Point2f> pts1_inliers, pts2_inliers;
    pts1_inliers.reserve(inliers);
    pts2_inliers.reserve(inliers);
    for (size_t i = 0; i < mask.rows; ++i) {
        if (mask.at<uchar>(static_cast<int>(i))) {
            pts1_inliers.push_back(pts1[i]);
            pts2_inliers.push_back(pts2[i]);
        }
    }

    cv::Mat pts4D;
    cv::triangulatePoints(P0, P1, pts1_inliers, pts2_inliers, pts4D);

    // Convert homogeneous coordinates to 3D
    for (int i = 0; i < pts4D.cols; ++i) {
        cv::Mat col = pts4D.col(i);
        double w = col.at<float>(3, 0);
        if (std::fabs(w) < 1e-6) continue;
        double X = col.at<float>(0, 0) / w;
        double Y = col.at<float>(1, 0) / w;
        double Z = col.at<float>(2, 0) / w;
        points3D.emplace_back(static_cast<float>(X),
                              static_cast<float>(Y),
                              static_cast<float>(Z));
    }

    if (points3D.empty()) {
        cout << "Triangulation produced no valid points." << endl;
        return points3D;
    }

    // 6) Normalize: center at origin and scale to fit roughly within [-1, 1]
    cv::Point3f centroid(0.0f, 0.0f, 0.0f);
    for (const auto& p : points3D) {
        centroid += p;
    }
    centroid *= (1.0f / static_cast<float>(points3D.size()));

    float maxDist = 0.0f;
    for (auto& p : points3D) {
        p -= centroid;
        float d = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
        if (d > maxDist) maxDist = d;
    }

    if (maxDist > 1e-6f) {
        float scale = 1.0f / maxDist;
        for (auto& p : points3D) {
            p.x *= scale;
            p.y *= scale;
            p.z *= scale;
        }
    }

    cout << "Reconstructed " << points3D.size() << " 3D points." << endl;
    return points3D;
}

// -----------------------------------------------------------------------------
// OpenGL buffer setup for point cloud
// -----------------------------------------------------------------------------

void uploadPointCloudToGPU(const vector<cv::Point3f>& points) {
    if (points.empty()) {
        numPoints = 0;
        return;
    }

    numPoints = static_cast<GLsizei>(points.size());

    if (vao == 0) {
        glGenVertexArrays(1, &vao);
    }
    if (vbo == 0) {
        glGenBuffers(1, &vbo);
    }

    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER,
                 points.size() * sizeof(cv::Point3f),
                 points.data(),
                 GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(cv::Point3f), (void*)0);

    glBindVertexArray(0);
}

// -----------------------------------------------------------------------------
// Export point cloud to PLY file
// -----------------------------------------------------------------------------

bool savePointCloudPLY(const string& filePath, const vector<cv::Point3f>& points) {
    if (points.empty()) {
        cout << "No points to save." << endl;
        return false;
    }
    std::ofstream f(filePath);
    if (!f.is_open()) {
        cout << "Failed to open file for writing: " << filePath << endl;
        return false;
    }
    f << "ply\nformat ascii 1.0\n"
      << "element vertex " << points.size() << "\n"
      << "property float x\nproperty float y\nproperty float z\n"
      << "end_header\n";
    for (const auto& p : points) {
        f << p.x << " " << p.y << " " << p.z << "\n";
    }
    f.close();
    cout << "Saved " << points.size() << " points to " << filePath << endl;
    return true;
}

// -----------------------------------------------------------------------------
// Initialization
// -----------------------------------------------------------------------------

void init(GLFWwindow* window) {
    // 1) Reconstruct a sparse 3D point cloud from two images
    cv::Mat img1, img2;
    if (!loadTwoImages(img1, img2)) {
        cout << "Proceeding without reconstruction (no point cloud)." << endl;
    } else {
        g_pointCloud = reconstructFromTwoImages(img1, img2);
        uploadPointCloudToGPU(g_pointCloud);
    }

    // 2) Setup OpenGL state
    renderingProgram = createShaderProgram();

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_PROGRAM_POINT_SIZE);
}

// -----------------------------------------------------------------------------
// Rendering
// -----------------------------------------------------------------------------

void display(GLFWwindow* window, double currentTime) {
    int width, height;
    glfwGetFramebufferSize(window, &width, &height);
    glViewport(0, 0, width, height);

    if (g_darkBackground)
        glClearColor(0.02f, 0.02f, 0.05f, 1.0f);
    else
        glClearColor(0.85f, 0.88f, 0.9f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glUseProgram(renderingProgram);

    // Build projection matrix
    float aspect = (height > 0) ? static_cast<float>(width) / static_cast<float>(height) : 1.0f;
    float proj[16];
    makePerspective(proj, g_fovY, aspect, 0.1f, 100.0f);

    // View: camera controlled by yaw/pitch/distance (with optional auto-orbit)
    float rotY[16];
    float rotX[16];
    float rot[16];
    float trans[16];
    float view[16];
    makeRotationY(rotY, g_yaw);
    makeRotationX(rotX, g_pitch);
    multiplyMat4(rotX, rotY, rot);
    makeTranslation(trans, 0.0f, 0.0f, -g_camDistance);
    multiplyMat4(trans, rot, view);

    GLint locProj = glGetUniformLocation(renderingProgram, "u_proj");
    GLint locView = glGetUniformLocation(renderingProgram, "u_view");
    GLint locPointSize = glGetUniformLocation(renderingProgram, "u_pointSize");
    if (locProj >= 0) glUniformMatrix4fv(locProj, 1, GL_FALSE, proj);
    if (locView >= 0) glUniformMatrix4fv(locView, 1, GL_FALSE, view);
    if (locPointSize >= 0) glUniform1f(locPointSize, g_pointSize);

    if (numPoints > 0 && vao != 0) {
        glBindVertexArray(vao);
        glDrawArrays(GL_POINTS, 0, numPoints);
        glBindVertexArray(0);
    }
}

// -----------------------------------------------------------------------------
// Entry point
// -----------------------------------------------------------------------------

int main() {
    if (!glfwInit()) {
        return EXIT_FAILURE;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    GLFWwindow* window = glfwCreateWindow(800, 600, "3D Reconstruction (SfM Demo)", nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        return EXIT_FAILURE;
    }

    glfwMakeContextCurrent(window);
    if (glewInit() != GLEW_OK) {
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }
    glfwSwapInterval(1);

    init(window);

    {
        char title[128];
        snprintf(title, sizeof(title), "3D Reconstruction (SfM) - %d points", static_cast<int>(numPoints));
        glfwSetWindowTitle(window, title);
    }

    cout << "Controls:\n"
         << "  Arrow keys : Rotate camera (yaw/pitch)\n"
         << "  Mouse drag : Orbit camera\n"
         << "  PageUp/Down: Zoom in/out\n"
         << "  [ and ]    : Decrease / increase point size\n"
         << "  Space      : Toggle auto-orbit on/off\n"
         << "  R          : Reset view\n"
         << "  Q          : Toggle dark/light background\n"
         << "  S          : Save point cloud to pointcloud.ply\n"
         << endl;

    double lastTime = glfwGetTime();

    while (!glfwWindowShouldClose(window)) {
        double currentTime = glfwGetTime();
        double deltaTime = currentTime - lastTime;
        lastTime = currentTime;

        processInput(window, deltaTime);
        display(window, currentTime);
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    glfwDestroyWindow(window);
    glfwTerminate();
    return EXIT_SUCCESS;
}