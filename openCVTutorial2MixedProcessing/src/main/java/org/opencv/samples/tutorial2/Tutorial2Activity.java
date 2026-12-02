package org.opencv.samples.tutorial2;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;

import org.opencv.android.BaseLoaderCallback;
import org.opencv.android.CameraBridgeViewBase.CvCameraViewFrame;
import org.opencv.android.LoaderCallbackInterface;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.android.CameraBridgeViewBase;
import org.opencv.android.CameraBridgeViewBase.CvCameraViewListener2;
import org.opencv.imgproc.Imgproc;
import org.opencv.core.*;
import org.opencv.highgui.*;

import android.app.Activity;
import android.content.Context;
import android.os.Bundle;
import android.util.Log;
import android.view.Menu;
import android.view.MenuItem;
import android.view.WindowManager;


public class Tutorial2Activity extends Activity implements CvCameraViewListener2 {
    private static final String    TAG = "OCVSample::Activity";

    private static final int       VIEW_MODE_RGB     = 0;
    private static final int       VIEW_MODE_SEG     = 1;
    private static final int       VIEW_MODE_JAVA    = 2;
    private static final int       VIEW_MODE_C = 3;



    private int                    mViewMode;
    private Mat                    mRgb;
    private Mat                    mIntermediateMat;
    private Mat                    mGray;
    private Mat                      mhsv;
    private Mat                     bin;
    private File                   mCascadeFile;
    private MenuItem               mItemPreviewRGB;
    private MenuItem               mItemPreviewSeg;
    private MenuItem               mItemPreviewJava;
    private MenuItem               mItemPreviewNativeC;


    private int hMin1 = 0;    ///   0  to   28 for
    private int hMax1 = 25;
    private int hMin2 = 165;  ///   0  to   28 for
    private int hMax2 = 180;
    private int sMin = 60;
    private int sMax = 255;
    private int vMin = 60;
    private int vMax = 255;

    private Scalar mLowerBound = new Scalar(0);
    private Scalar mUpperBound = new Scalar(0);

    private CameraBridgeViewBase   mOpenCvCameraView;

    private BaseLoaderCallback  mLoaderCallback = new BaseLoaderCallback(this) {
        @Override
        public void onManagerConnected(int status) {
            switch (status) {
                case LoaderCallbackInterface.SUCCESS:
                {
                    Log.i(TAG, "OpenCV loaded successfully");

                    // Load native library after(!) OpenCV initialization
                    System.loadLibrary("mixed_sample");

                    try {
                        InputStream is = getResources().getAssets().open("40.xml");
                        File cascadeDir = getDir("cascade", Context.MODE_PRIVATE);
                        mCascadeFile = new File(cascadeDir, "face_frontal.xml");


                        FileOutputStream  os = new FileOutputStream(mCascadeFile);

                        byte[] buffer = new byte[4096];
                        int bytesRead;
                        while ((bytesRead = is.read(buffer)) != -1) {
                            os.write(buffer, 0, bytesRead);
                        }

                        is.close();
                        os.close();
                    } catch (IOException e) {
                        Log.i(TAG, "face cascade not found");
                    }



                    mOpenCvCameraView.enableView();
                  mOpenCvCameraView.enableFpsMeter();
                } break;
                default:
                {
                    super.onManagerConnected(status);
                } break;
            }
        }
    };

    public Tutorial2Activity() {
        Log.i(TAG, "Instantiated new " + this.getClass());
    }

    /** Called when the activity is first created. */
    @Override
    public void onCreate(Bundle savedInstanceState) {
        Log.i(TAG, "called onCreate");
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        setContentView(R.layout.tutorial2_surface_view);

        mOpenCvCameraView = (CameraBridgeViewBase) findViewById(R.id.tutorial2_activity_surface_view);
       // mOpenCvCameraView.setMaxFrameSize(640, 480);
        mOpenCvCameraView.setCvCameraViewListener(this);
    }

    @Override
    public boolean onCreateOptionsMenu(Menu menu) {
        Log.i(TAG, "called onCreateOptionsMenu");
        mItemPreviewRGB = menu.add("Preview RGB");
        mItemPreviewSeg = menu.add("RED Color Seg");
        mItemPreviewJava = menu.add("Java");
        mItemPreviewNativeC = menu.add("Native C");


        return true;
    }

    @Override
    public void onPause()
    {
        super.onPause();
        if (mOpenCvCameraView != null)
            mOpenCvCameraView.disableView();
    }

    @Override
    public void onResume()
    {
        super.onResume();
        OpenCVLoader.initAsync(OpenCVLoader.OPENCV_VERSION_2_4_3, this, mLoaderCallback);
    }

    public void onDestroy() {
        super.onDestroy();
        if (mOpenCvCameraView != null)
            mOpenCvCameraView.disableView();
    }

    public void onCameraViewStarted(int width, int height) {
        mRgb = new Mat(height, width, CvType.CV_8UC3);
        mIntermediateMat = new Mat(height, width, CvType.CV_8UC3);
        mGray = new Mat(height, width, CvType.CV_8UC1);
        mhsv = new Mat(height, width, CvType.CV_8UC3);
        bin = new Mat(height,width,CvType.CV_8UC1);
    }

    public void onCameraViewStopped() {
        mRgb.release();
        mGray.release();
        mhsv.release();
        mIntermediateMat.release();
    }

    public Mat onCameraFrame(CvCameraViewFrame inputFrame) {
        final int viewMode = mViewMode;
        switch (viewMode) {
            case VIEW_MODE_SEG:
                // input frame has gray scale format
                mRgb = inputFrame.rgba();

                //   Imgproc.resize(mRgb,mRgb,new Size(640,480));

                Imgproc.cvtColor(mRgb, mhsv, Imgproc.COLOR_RGB2HSV);
                mLowerBound.val[0] = 20;
                mLowerBound.val[1] = 0;

                mLowerBound.val[2] = 0;
                Core.add(mhsv, mLowerBound, mhsv);

                //  Mat bin=new Mat(mRgb.rows(),mRgb.cols(),CvType.CV_8UC1);
                mLowerBound.val[0] = hMin1;
                mUpperBound.val[0] = hMax1;

                //  mLowerBound.val[1] = hMin2;
                // mUpperBound.val[1] = hMax2;

                mLowerBound.val[1] = sMin;
                mUpperBound.val[1] = sMax;

                mLowerBound.val[2] = vMin;
                mUpperBound.val[2] = vMax;
                Core.inRange(mhsv, mLowerBound, mUpperBound, bin);
                mRgb = bin;
                break;

            case VIEW_MODE_RGB:
                // input frame has RBGA format
                mRgb = inputFrame.rgba();
                break;
            case VIEW_MODE_JAVA:
                // input frame has gray scale format
                mRgb = inputFrame.rgba();

                //   Imgproc.resize(mRgb,mRgb,new Size(640,480));

                Imgproc.cvtColor(mRgb, mhsv, Imgproc.COLOR_RGB2HSV);
                mLowerBound.val[0] = 20;
                mLowerBound.val[1] = 0;

                mLowerBound.val[2] = 0;
                Core.add(mhsv, mLowerBound, mhsv);

                //  Mat bin=new Mat(mRgb.rows(),mRgb.cols(),CvType.CV_8UC1);
                mLowerBound.val[0] = hMin1;
                mUpperBound.val[0] = hMax1;

                //  mLowerBound.val[1] = hMin2;
                // mUpperBound.val[1] = hMax2;

                mLowerBound.val[1] = sMin;
                mUpperBound.val[1] = sMax;

                mLowerBound.val[2] = vMin;
                mUpperBound.val[2] = vMax;
                Core.inRange(mhsv, mLowerBound, mUpperBound, bin);

          /*      byte [] pixelValue=new byte[3];
                for(int i=0;i<mhsv.rows();i++){
                    for(int j=0;j<mhsv.cols();j++)
                    {


                     //   bin.put(i, j,new byte[]{0});
                         mhsv.get(i, j,pixelValue);
                        byte hueChannelValue=pixelValue[0];
                        byte satChannelValue=pixelValue[1];
                        byte valChannelValue=pixelValue[2];
                   /*   if((hueChannelValue>=hMin1 &&hueChannelValue<=hMax1)||(hueChannelValue>=hMin2 &&hueChannelValue<=hMax2)){
                             if(satChannelValue>=sMin && satChannelValue<=sMax){
                                 if(valChannelValue>=vMin &&valChannelValue<=vMax) {
                                    bin.put(i, j,new byte[]{127});
                             }}}
                    }
                }*/


                Mat kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(3, 3));
                Imgproc.erode(bin, bin, kernel);
                Imgproc.dilate(bin, bin, kernel);
                Mat cannyEdges = new Mat();
                Imgproc.GaussianBlur(bin, bin, new Size(5, 5), 1.5);

                Imgproc.Canny(bin, cannyEdges, 50, 150);


                Mat circles = new Mat();
                Imgproc.HoughCircles(cannyEdges, circles, Imgproc.CV_HOUGH_GRADIENT, 1, cannyEdges.rows() / 4, 100, 50, 6, 50);

                Mat houghCircles = new Mat();

                houghCircles.create(cannyEdges.rows(), cannyEdges.cols(), CvType.CV_8UC1);

                for (int i = 0; i < circles.cols(); i++) {
                    double[] parameters = circles.get(0, i);
                    double x, y;
                    int r;
                    x = parameters[0];
                    y = parameters[1];
                    r = (int) parameters[2];
                    Point center = new Point(x, y);
//Drawing circles on an image
                    Core.circle(mRgb, center, r,
                            new Scalar(0, 255, 0), 2);
                }
                // mRgb=cannyEdges;
                break;
            case VIEW_MODE_C:
                // input frame has RGBA format

                mRgb = inputFrame.rgba();
                // mGray = inputFrame.gray();
                FindFeatures(mCascadeFile.getAbsolutePath(), mGray.getNativeObjAddr(), mRgb.getNativeObjAddr());
                // mRgb=mhsv;
                break;
        }

       return mRgb;
               }

    public boolean onOptionsItemSelected(MenuItem item) {
        Log.i(TAG, "called onOptionsItemSelected; selected item: " + item);

        if (item == mItemPreviewRGB) {
            mViewMode = VIEW_MODE_RGB;
        } else if (item == mItemPreviewSeg) {
            mViewMode = VIEW_MODE_SEG;
        } else if (item == mItemPreviewJava) {
            mViewMode = VIEW_MODE_JAVA;
        } else if (item == mItemPreviewNativeC) {
            mViewMode = VIEW_MODE_C;
        }



        return true;
    }

    public native void FindFeatures(String filename,long matAddrGr, long matAddrRgb);





}
