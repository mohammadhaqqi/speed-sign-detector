// Speed-limit sign detection pipeline (portable C++, OpenCV 4).
// Ported from the Android app's jni_part.cpp.
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/ml.hpp>
#include <string>

class SpeedSignPipeline {
public:
    // Loads the MLP trained for digit OCR (node "DigitOCR" in 40.xml).
    bool loadModel(const std::string& path);

    // frame: CV_8UC3 RGB image. It is annotated in place (detected circles,
    // the confirmed sign crop in the top-left corner and its label).
    // Returns the confirmed speed limit, or 0 when no sign is confirmed.
    int process(cv::Mat& frame);

private:
    cv::Ptr<cv::ml::ANN_MLP> net_;
    int counters_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int currentSpeed_ = 0;
};
