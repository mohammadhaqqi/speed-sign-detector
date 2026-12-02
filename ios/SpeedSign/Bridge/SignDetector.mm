// OpenCV headers must come before Apple headers (macro clashes such as NO / YES).
#include "SpeedSignPipeline.hpp"
#include <opencv2/imgproc.hpp>
#include <memory>

#import "SignDetector.h"

@implementation SignDetectionResult
- (instancetype)initWithImage:(UIImage *)image speedLimit:(NSInteger)speedLimit {
    if ((self = [super init])) {
        _annotatedImage = image;
        _speedLimit = speedLimit;
    }
    return self;
}
@end

static UIImage *ImageFromRGBMat(const cv::Mat &rgb) {
    NSData *data = [NSData dataWithBytes:rgb.data length:rgb.step[0] * rgb.rows];
    CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
    CGDataProviderRef provider = CGDataProviderCreateWithCFData((__bridge CFDataRef)data);
    CGImageRef cgImage = CGImageCreate(rgb.cols, rgb.rows, 8, 24, rgb.step[0], colorSpace,
                                       kCGImageAlphaNone | kCGBitmapByteOrderDefault,
                                       provider, NULL, false, kCGRenderingIntentDefault);
    UIImage *image = [UIImage imageWithCGImage:cgImage];
    CGImageRelease(cgImage);
    CGDataProviderRelease(provider);
    CGColorSpaceRelease(colorSpace);
    return image;
}

@implementation SignDetector {
    std::unique_ptr<SpeedSignPipeline> _pipeline;
}

- (nullable instancetype)initWithModelPath:(NSString *)modelPath {
    if ((self = [super init])) {
        _pipeline = std::make_unique<SpeedSignPipeline>();
        if (!_pipeline->loadModel(modelPath.UTF8String)) {
            return nil;
        }
    }
    return self;
}

- (SignDetectionResult *)processPixelBuffer:(CVPixelBufferRef)pixelBuffer {
    CVPixelBufferLockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
    const int width = (int)CVPixelBufferGetWidth(pixelBuffer);
    const int height = (int)CVPixelBufferGetHeight(pixelBuffer);
    const size_t bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer);
    cv::Mat bgra(height, width, CV_8UC4, CVPixelBufferGetBaseAddress(pixelBuffer), bytesPerRow);
    cv::Mat rgb;
    cv::cvtColor(bgra, rgb, cv::COLOR_BGRA2RGB);
    CVPixelBufferUnlockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);

    const int speed = _pipeline->process(rgb);
    return [[SignDetectionResult alloc] initWithImage:ImageFromRGBMat(rgb) speedLimit:speed];
}

@end
