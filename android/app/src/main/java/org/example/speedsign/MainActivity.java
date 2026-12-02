package org.example.speedsign;

import android.os.Bundle;
import android.view.View;
import android.view.WindowManager;
import android.widget.TextView;

import org.opencv.android.CameraActivity;
import org.opencv.android.CameraBridgeViewBase;
import org.opencv.android.CameraBridgeViewBase.CvCameraViewFrame;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.Mat;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Collections;
import java.util.List;

public class MainActivity extends CameraActivity implements CameraBridgeViewBase.CvCameraViewListener2 {

    private CameraBridgeViewBase cameraView;
    private TextView badge;
    private TextView status;
    private boolean ready;
    private int shownSpeed = -1;

    private static native boolean nativeInit(String modelPath);
    private static native int nativeProcess(long rgbaAddr);

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        setContentView(R.layout.activity_main);

        badge = findViewById(R.id.badge);
        status = findViewById(R.id.status);
        cameraView = findViewById(R.id.camera);

        if (!OpenCVLoader.initLocal()) {
            status.setText(R.string.opencv_failed);
            return;
        }
        System.loadLibrary("speedsign");

        try {
            ready = nativeInit(copyAsset("40.xml").getAbsolutePath());
        } catch (IOException e) {
            ready = false;
        }
        if (!ready) {
            status.setText(R.string.model_failed);
            return;
        }

        // The detector's thresholds (circle radius 6..50 px) were tuned for ~640x480 frames.
        cameraView.setMaxFrameSize(640, 480);
        cameraView.setCameraIndex(CameraBridgeViewBase.CAMERA_ID_BACK);
        cameraView.setCvCameraViewListener(this);
        cameraView.setVisibility(View.VISIBLE);
        status.setText(R.string.point_camera);
    }

    private File copyAsset(String name) throws IOException {
        File out = new File(getCacheDir(), name);
        try (InputStream in = getAssets().open(name); OutputStream os = new FileOutputStream(out)) {
            byte[] buffer = new byte[64 * 1024];
            int n;
            while ((n = in.read(buffer)) != -1) os.write(buffer, 0, n);
        }
        return out;
    }

    @Override
    protected List<? extends CameraBridgeViewBase> getCameraViewList() {
        return Collections.singletonList(cameraView);
    }

    @Override
    public void onResume() {
        super.onResume();
        if (ready) cameraView.enableView();
    }

    @Override
    public void onPause() {
        super.onPause();
        if (cameraView != null) cameraView.disableView();
    }

    @Override
    public void onDestroy() {
        super.onDestroy();
        if (cameraView != null) cameraView.disableView();
    }

    @Override
    public void onCameraViewStarted(int width, int height) {
    }

    @Override
    public void onCameraViewStopped() {
    }

    @Override
    public Mat onCameraFrame(CvCameraViewFrame inputFrame) {
        Mat rgba = inputFrame.rgba();
        final int speed = nativeProcess(rgba.getNativeObjAddr());
        if (speed != shownSpeed) {
            shownSpeed = speed;
            runOnUiThread(() -> {
                badge.setText(speed > 0 ? String.valueOf(speed) : "");
                badge.setVisibility(speed > 0 ? View.VISIBLE : View.GONE);
            });
        }
        return rgba;
    }
}
