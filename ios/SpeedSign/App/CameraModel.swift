import AVFoundation
import UIKit

/// Captures 640x480 frames from the back camera and runs the sign detector on each one.
final class CameraModel: NSObject, ObservableObject {
    @Published private(set) var frame: UIImage?
    @Published private(set) var speedLimit = 0
    @Published private(set) var errorMessage: String?

    private let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "speedsign.camera.session")
    private let videoQueue = DispatchQueue(label: "speedsign.camera.frames")
    private var detector: SignDetector?
    private var isConfigured = false

    func start() {
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
            guard let self else { return }
            guard granted else {
                self.publishError("لا يوجد إذن لاستخدام الكاميرا. فعّله من الإعدادات.")
                return
            }
            self.sessionQueue.async {
                if !self.isConfigured { self.configureSession() }
                if self.isConfigured && !self.session.isRunning { self.session.startRunning() }
            }
        }
    }

    func stop() {
        sessionQueue.async {
            if self.session.isRunning { self.session.stopRunning() }
        }
    }

    private func configureSession() {
        guard let modelPath = Bundle.main.path(forResource: "40", ofType: "xml"),
              let detector = SignDetector(modelPath: modelPath) else {
            publishError("تعذّر تحميل نموذج الشبكة العصبية (40.xml).")
            return
        }
        self.detector = detector

        session.beginConfiguration()
        defer { session.commitConfiguration() }

        // The detector's thresholds (circle radius 6...50 px) were tuned for ~640x480 frames.
        session.sessionPreset = .vga640x480

        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else {
            publishError("تعذّر فتح الكاميرا الخلفية.")
            return
        }
        session.addInput(input)

        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: videoQueue)
        guard session.canAddOutput(output) else {
            publishError("تعذّر إعداد مخرجات الكاميرا.")
            return
        }
        session.addOutput(output)

        // The app runs in landscape (home side on the right), which is the sensor's native orientation,
        // so frames arrive upright and the digits reach the network the right way up.
        if let connection = output.connection(with: .video) {
            if #available(iOS 17.0, *) {
                if connection.isVideoRotationAngleSupported(0) { connection.videoRotationAngle = 0 }
            } else if connection.isVideoOrientationSupported {
                connection.videoOrientation = .landscapeRight
            }
        }

        isConfigured = true
    }

    private func publishError(_ message: String) {
        DispatchQueue.main.async { self.errorMessage = message }
    }
}

extension CameraModel: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let detector, let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let result = detector.process(pixelBuffer)
        DispatchQueue.main.async {
            self.frame = result.annotatedImage
            self.speedLimit = result.speedLimit
        }
    }
}
