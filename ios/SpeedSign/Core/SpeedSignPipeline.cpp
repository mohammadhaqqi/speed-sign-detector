#include "SpeedSignPipeline.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <string>
#include <vector>

namespace {

const int kScale = 40;                       // digits are resized to 40x40
const int kAttributes = kScale * kScale;     // 1600 network inputs
const int kClasses = 9;                      // 8 speeds + "not a sign"
const int kSpeeds[8] = {20, 30, 50, 60, 70, 80, 100, 120};
const int kSignThreshold = 3;                // consecutive confident frames
const float kMinConfidence = 0.9f;

// Red in OpenCV HSV (8-bit hue is 0..179, so red wraps around both ends).
// The Android version used 235..255 for the upper range, which never matched.
const int hMin1 = 0, hMax1 = 10;
const int hMin2 = 166, hMax2 = 179;
const int sMin = 60, sMax = 255;
const int vMin = 60, vMax = 255;

cv::Mat redMask(const cv::Mat& hsv) {
    cv::Mat low, high, mask;
    cv::inRange(hsv, cv::Scalar(hMin1, sMin, vMin), cv::Scalar(hMax1, sMax, vMax), low);
    cv::inRange(hsv, cv::Scalar(hMin2, sMin, vMin), cv::Scalar(hMax2, sMax, vMax), high);
    cv::bitwise_or(low, high, mask);
    return mask;
}

// Keeps the dark pixels (the digits) inside 80% of the sign's circle.
cv::Mat extractNumber(const cv::Mat& rgb, cv::Mat bin) {
    const int rows = rgb.rows, cols = rgb.cols;

    cv::dilate(bin, bin, cv::Mat::ones(3, 3, CV_8U));

    cv::Mat gray;
    cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);

    cv::Mat inner = cv::Mat::zeros(rows, cols, CV_8U);
    cv::circle(inner, cv::Point(cols / 2, rows / 2), int(cols / 2 * 0.8), cv::Scalar(255), -1);
    cv::Mat outer;
    cv::bitwise_not(inner, outer);

    cv::Mat insideGray;
    cv::bitwise_and(gray, inner, insideGray);
    const double sum = cv::sum(insideGray)[0];
    const int mean = int(sum / ((rows / 2) * (cols / 2) * 0.64 * 3.141));  // 0.64 = 0.8^2

    cv::Mat withoutRed, masked;
    cv::bitwise_or(gray, bin, withoutRed);
    cv::bitwise_or(withoutRed, outer, masked);

    cv::Mat result;  // 255 where darker than (mean - 10), else 0
    cv::compare(masked, double(mean - 10), result, cv::CMP_LE);
    return result;
}

// Crops to the bounding box of rows/columns holding more than 2 white pixels.
cv::Mat cropByProjection(const cv::Mat& img) {
    const int cropThreshold = 2;
    int x1 = 0, x2 = 0, y1 = 0, y2 = 0;

    for (int i = 0; i < img.cols; i++)
        if (cv::countNonZero(img.col(i)) > cropThreshold) { x1 = i; break; }
    for (int i = img.cols - 1; i >= 0; i--)
        if (cv::countNonZero(img.col(i)) > cropThreshold) { x2 = i; break; }
    for (int i = 0; i < img.rows; i++)
        if (cv::countNonZero(img.row(i)) > cropThreshold) { y1 = i; break; }
    for (int i = img.rows - 1; i >= 0; i--)
        if (cv::countNonZero(img.row(i)) > cropThreshold) { y2 = i; break; }

    return img(cv::Rect(x1, y1, x2 - x1 + 1, y2 - y1 + 1)).clone();
}

// Nearest-neighbour downscale to kScale x kScale (same sampling as the original).
cv::Mat scaleDown(const cv::Mat& img) {
    cv::Mat out(kScale, kScale, CV_8U, cv::Scalar(0));
    for (int x = 0; x < kScale; x++)
        for (int y = 0; y < kScale; y++)
            out.at<uchar>(x, y) = img.at<uchar>(x * img.rows / kScale, y * img.cols / kScale);
    return out;
}

void thinningIteration(cv::Mat& im, int iter) {
    cv::Mat marker = cv::Mat::ones(im.size(), CV_8UC1);
    for (int i = 1; i < im.rows - 1; i++) {
        for (int j = 1; j < im.cols - 1; j++) {
            if (im.at<uchar>(i, j) != 1) continue;
            const uchar p2 = im.at<uchar>(i - 1, j);
            const uchar p3 = im.at<uchar>(i - 1, j + 1);
            const uchar p4 = im.at<uchar>(i, j + 1);
            const uchar p5 = im.at<uchar>(i + 1, j + 1);
            const uchar p6 = im.at<uchar>(i + 1, j);
            const uchar p7 = im.at<uchar>(i + 1, j - 1);
            const uchar p8 = im.at<uchar>(i, j - 1);
            const uchar p9 = im.at<uchar>(i - 1, j - 1);

            const int A = (p2 == 0 && p3 == 1) + (p3 == 0 && p4 == 1) +
                          (p4 == 0 && p5 == 1) + (p5 == 0 && p6 == 1) +
                          (p6 == 0 && p7 == 1) + (p7 == 0 && p8 == 1) +
                          (p8 == 0 && p9 == 1) + (p9 == 0 && p2 == 1);
            const int B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
            const int m1 = iter == 0 ? (p2 * p4 * p6) : (p2 * p4 * p8);
            const int m2 = iter == 0 ? (p4 * p6 * p8) : (p2 * p6 * p8);

            if (A == 1 && B >= 2 && B <= 6 && m1 == 0 && m2 == 0)
                marker.at<uchar>(i, j) = 0;
        }
    }
    im &= marker;
}

// Zhang-Suen thinning. Input 0..255, output 0/255.
cv::Mat thinning(const cv::Mat& im) {
    cv::Mat padded = cv::Mat::zeros(im.rows + 2, im.cols + 2, CV_8U);
    cv::Mat binary = (im >= 20) / 255;  // 0/1
    binary.copyTo(padded(cv::Rect(1, 1, im.cols, im.rows)));

    cv::Mat prev = cv::Mat::zeros(padded.size(), CV_8U), diff;
    do {
        thinningIteration(padded, 0);
        thinningIteration(padded, 1);
        cv::absdiff(padded, prev, diff);
        padded.copyTo(prev);
    } while (cv::countNonZero(diff) > 0);

    cv::Mat result = padded(cv::Rect(1, 1, im.cols, im.rows)).clone();
    result *= 255;
    return result;
}

cv::Mat toFeatureRow(const cv::Mat& img) {
    cv::Mat row(1, kAttributes, CV_32F);
    for (int x = 0; x < kScale; x++)
        for (int y = 0; y < kScale; y++)
            row.at<float>(0, x * kScale + y) = img.at<uchar>(x, y) == 255 ? 1.f : 0.f;
    return row;
}

}  // namespace

bool SpeedSignPipeline::loadModel(const std::string& path) {
    try {
        net_ = cv::Algorithm::load<cv::ml::ANN_MLP>(path, "DigitOCR");
    } catch (const cv::Exception&) {
        net_.release();
    }
    return net_ && net_->isTrained();
}

int SpeedSignPipeline::process(cv::Mat& frame) {
    if (!net_) return 0;

    const cv::Mat original = frame.clone();

    cv::Mat hsv;
    cv::cvtColor(frame, hsv, cv::COLOR_RGB2HSV);
    cv::Mat bin = redMask(hsv);
    cv::GaussianBlur(bin, bin, cv::Size(5, 5), 1.5);

    std::vector<cv::Vec3f> circles;
    cv::HoughCircles(bin, circles, cv::HOUGH_GRADIENT,
                     2,             // accumulator resolution = image / 2
                     bin.rows / 4,  // min distance between centres
                     100, 50,       // Canny high threshold, accumulator threshold
                     6, 50);        // min / max radius

    cv::Mat classOut;
    for (const cv::Vec3f& c : circles) {
        const int x = cvRound(c[0]), y = cvRound(c[1]), r = cvRound(c[2]);
        cv::circle(frame, cv::Point(x, y), r, cv::Scalar(255, 0, 0), 3);

        if (r <= 0 || x - r < 0 || y - r < 0 || x + r > frame.cols || y + r > frame.rows)
            continue;

        const cv::Rect roi(x - r, y - r, 2 * r, 2 * r);
        const cv::Mat crop = original(roi).clone();
        const cv::Mat number = extractNumber(crop, bin(roi).clone());
        const cv::Mat features = toFeatureRow(thinning(scaleDown(cropByProjection(number))));

        net_->predict(features, classOut);

        int maxIndex = 0;
        float maxValue = classOut.at<float>(0, 0);
        for (int i = 1; i < kClasses; i++) {
            const float v = classOut.at<float>(0, i);
            if (v > maxValue) { maxValue = v; maxIndex = i; }
        }

        if (maxValue > kMinConfidence) {
            // Same class again -> count up; anything else resets the others.
            const int previous = maxIndex < 8 ? counters_[maxIndex] : 0;
            std::fill(std::begin(counters_), std::end(counters_), 0);
            if (maxIndex < 8) counters_[maxIndex] = previous + 1;
            currentSpeed_ = 0;
        }

        for (int i = 0; i < 8; i++) {
            if (counters_[i] >= kSignThreshold) {
                currentSpeed_ = kSpeeds[i];
                crop.copyTo(frame(cv::Rect(0, 0, crop.cols, crop.rows)));
                break;
            }
        }
    }

    if (currentSpeed_ > 0) {
        cv::putText(frame, "sign " + std::to_string(currentSpeed_), cv::Point(frame.cols / 2, 32),
                    cv::FONT_HERSHEY_COMPLEX_SMALL, 1.5, cv::Scalar(255, 0, 0), 2);
    }
    return currentSpeed_;
}
