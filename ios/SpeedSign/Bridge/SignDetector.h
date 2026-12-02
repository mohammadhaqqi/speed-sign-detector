// Objective-C interface to the C++ pipeline, visible from Swift.
// Keep this header free of C++ so the Swift bridging header can import it.
#import <UIKit/UIKit.h>
#import <CoreVideo/CoreVideo.h>

NS_ASSUME_NONNULL_BEGIN

@interface SignDetectionResult : NSObject
@property (nonatomic, readonly) UIImage *annotatedImage;
/// Confirmed speed limit (20, 30, 50, 60, 70, 80, 100, 120), or 0 when none.
@property (nonatomic, readonly) NSInteger speedLimit;
@end

@interface SignDetector : NSObject
/// Returns nil if the neural network model cannot be loaded.
- (nullable instancetype)initWithModelPath:(NSString *)modelPath;
- (instancetype)init NS_UNAVAILABLE;
/// Expects a kCVPixelFormatType_32BGRA buffer. Not thread-safe: call from one queue.
- (SignDetectionResult *)processPixelBuffer:(CVPixelBufferRef)pixelBuffer NS_SWIFT_NAME(process(_:));
@end

NS_ASSUME_NONNULL_END
