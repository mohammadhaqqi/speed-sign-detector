import SwiftUI

struct ContentView: View {
    @StateObject private var camera = CameraModel()

    var body: some View {
        ZStack(alignment: .topTrailing) {
            Color.black.ignoresSafeArea()

            if let frame = camera.frame {
                Image(uiImage: frame)
                    .resizable()
                    .scaledToFit()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                Text(camera.errorMessage ?? "جارٍ تشغيل الكاميرا…")
                    .foregroundColor(.white)
                    .multilineTextAlignment(.center)
                    .padding()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }

            if camera.speedLimit > 0 {
                SpeedBadge(speed: camera.speedLimit)
                    .padding(24)
                    .transition(.scale)
            }
        }
        .animation(.easeOut(duration: 0.2), value: camera.speedLimit)
        .onAppear { camera.start() }
        .onDisappear { camera.stop() }
    }
}

private struct SpeedBadge: View {
    let speed: Int

    var body: some View {
        ZStack {
            Circle().fill(Color.white)
            Circle().strokeBorder(Color.red, lineWidth: 12)
            Text("\(speed)")
                .font(.system(size: 42, weight: .heavy, design: .rounded))
                .foregroundColor(.black)
        }
        .frame(width: 112, height: 112)
        .shadow(radius: 6)
        .accessibilityLabel("حد السرعة \(speed)")
    }
}
