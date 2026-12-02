#include <jni.h>
#include <memory>
#include <string>

#include <opencv2/imgproc.hpp>

#include "SpeedSignPipeline.hpp"

namespace {
std::unique_ptr<SpeedSignPipeline> gPipeline;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_org_example_speedsign_MainActivity_nativeInit(JNIEnv* env, jclass, jstring jModelPath) {
    const char* chars = env->GetStringUTFChars(jModelPath, nullptr);
    const std::string modelPath(chars);
    env->ReleaseStringUTFChars(jModelPath, chars);

    auto pipeline = std::make_unique<SpeedSignPipeline>();
    if (!pipeline->loadModel(modelPath)) return JNI_FALSE;
    gPipeline = std::move(pipeline);
    return JNI_TRUE;
}

// Processes one RGBA camera frame in place and returns the confirmed speed limit (0 = none).
extern "C" JNIEXPORT jint JNICALL
Java_org_example_speedsign_MainActivity_nativeProcess(JNIEnv*, jclass, jlong rgbaAddr) {
    if (!gPipeline) return 0;
    cv::Mat& rgba = *reinterpret_cast<cv::Mat*>(rgbaAddr);
    cv::Mat rgb;
    cv::cvtColor(rgba, rgb, cv::COLOR_RGBA2RGB);
    const int speed = gPipeline->process(rgb);
    cv::cvtColor(rgb, rgba, cv::COLOR_RGB2RGBA);
    return speed;
}
