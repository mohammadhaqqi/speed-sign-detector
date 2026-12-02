#include <jni.h>
#include <opencv2/core/core.hpp>
#include<opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/features2d/features2d.hpp>
#include<opencv/cv.h>
#include "opencv2/opencv.hpp"



#include <vector>
#include<time.h>

using namespace std;
using namespace cv;

uint8_t hMin1 = 0;    ///   0  to   28 for
uint8_t hMax1 = 10;
uint8_t hMin2 = 235;  ///   0  to   28 for
uint8_t hMax2 = 255;
uint8_t sMin = 60;
uint8_t sMax = 255;
uint8_t vMin = 60;
uint8_t vMax = 255;


#define scaleimg 40


#define ATTRIBUTES 1600  //Number of pixels per sample.16X16
#define CLASSES 9                  //Number of distinct labels.

//void toGray(Mat &img,Mat &mGray);
void RGB2HSV(cv::Mat imageRGB,Mat &imageHSV);
cv::Mat HSVImage2Binary(cv::Mat imageHSV);
Mat extract_number(Mat rgb_img,Mat bin_img);
void cropImageusingprojection(Mat originalImage,Mat &croppedImage);
Mat thinning(Mat im);
void thinningIteration(cv::Mat& im, int iter);
void scaleDownImage(cv::Mat &originalImg,cv::Mat &scaledDownImage );
void convert2dmatto1d(cv::Mat &originalImg,cv::Mat &outputImg );
int valueRGB2HSV(uint8_t bB,uint8_t bG,uint8_t bR,uint8_t  &bH,uint8_t &bS,uint8_t &bV);



struct lut{
	uint8_t hue,sat,val;
};

lut  RGB_HSV_LUT[256][256][256];

int counter1=0;
uint8_t R,G,B;
uint8_t	H,S,V;


int countersign20=0,countersign30=0,countersign50=0,countersign60=0,countersign70=0,countersign80=0,countersign100=0,countersign120=0;
char text[255];
extern "C" {
JNIEXPORT void JNICALL Java_org_opencv_samples_tutorial2_Tuturial2Activity_FindFeatures(JNIEnv* , jobject, jstring , jlong , jlong );

JNIEXPORT void JNICALL Java_org_opencv_samples_tutorial2_Tutorial2Activity_FindFeatures(JNIEnv* jenv, jobject, jstring jFileName,jlong addrGray, jlong addrRgba)
{
	const char* jnamestr = jenv->GetStringUTFChars(jFileName, NULL);
	string stdFileName(jnamestr);
	Mat& bin  = *(Mat*)addrGray;
	Mat& mRgb = *(Mat*)addrRgba;
	vector<KeyPoint> v;






	//read the model from the XML file and create the neural network.
	CvANN_MLP nnetwork;
	CvFileStorage* storage = cvOpenFileStorage( stdFileName.c_str(), 0, CV_STORAGE_READ );
	CvFileNode *n = cvGetFileNodeByName(storage,0,"DigitOCR");
	nnetwork.read(storage,n);
	cvReleaseFileStorage(&storage);

	cv::Mat croppedbin,croppedImage,matzero,matone,checkmean,result;
	int  x_center,y_center,r_radius;
	int maxIndex = 0;

	cv::Mat classOut=cv::Mat::zeros(1,CLASSES,CV_32F);int index;
	float maxValue=classOut.at<float>(0,0);
	float value;
	Mat rgbcopy;
	mRgb.copyTo(rgbcopy);

	std::vector<cv::Vec3f> vecCircles;				// 3 element vector of floats, this will be the pass by reference output of HoughCircles()
	std::vector<cv::Vec3f>::iterator itrCircles;	// iterator for the circles vector


	// toGray(mRgb,mGray);

	cv::Mat data(1,ATTRIBUTES,CV_32F);
	double elapsed = 0;
	int last_time = 0;
	int num_frames = 0;

	Mat hsv=cv::Mat::zeros(mRgb.rows, mRgb.cols, CV_8UC3);;
	 //   RGB2HSV(mRgb,hsv);

  cvtColor(mRgb, hsv, CV_RGB2HSV);

  	bin=HSVImage2Binary(hsv);

/*
	//  sprintf(text, "cols  %d  rows  %d",bin.cols,bin.rows);
	// cv::putText(bin, std::string(text), cv::Point(6,32),cv::FONT_HERSHEY_COMPLEX_SMALL, 1, cv::Scalar(255));
counter1++;
	int cols=mRgb.cols;
	int rows=mRgb.rows;


	sprintf(text, "                 H      %d",counter1);
	cv::putText(bin, std::string(text), cv::Point(6,32),cv::FONT_HERSHEY_COMPLEX_SMALL, 1, cv::Scalar(255));
	mRgb=hsv;

	if(counter1=1)
	{
	B=0;
	do{
		G=0;
		do{
			R=0;
			do{
				valueRGB2HSV(B,G,R,H,S,V);
				RGB_HSV_LUT[R][G][B].hue=H;
				RGB_HSV_LUT[R][G][B].sat=S;
				RGB_HSV_LUT[R][G][B].val=V;

			/*	if((H>=hMin1 &&H<=hMax1)||(H>=hMin2 &&H<=hMax2)){
				if(S>=sMin && S<=sMax) {
				if(V>=vMin && V<=vMax) {
				RGB_HSV_LUT[R][G][B].hue = 255;
				}}}

			R++;
			}while(R!=0);
		G++;
		}while(G!=0);
	B++;
	}while(B!=0);
	}



//readimage(mRgb,hsv);

	for ( int row=0;row<rows; row++)
	{
	for (int  col=0; col<cols; col++)
	{
	address= 3*(row * cols  + col) ;
	B =mRgb.data[address];// Blue component
	G =mRgb.data[address + 1];// Green component
	R =mRgb.data[address+2];// Red component
		hsv.data[ address ]=B;
		hsv.data[ address+1 ]=G;
		hsv.data[ address+2 ]=R;
	}}
*/


	cv::GaussianBlur(bin,bin,cv::Size(5,5),1.5);
	cv::HoughCircles(bin,				// input image
					 vecCircles,				// function output (must be a standard template library vector
					 CV_HOUGH_GRADIENT,			// two-pass algorithm for detecting circles, this is the only choice available
					 2,							// size of image / this value = "accumulator resolution", i.e. accum res = size of image / 2
					 bin.rows / 4,		// min distance in pixels between the centers of the detected circles
					 100,						// high threshold of Canny edge detector (called by cvHoughCircles)
					 50,						// low threshold of Canny edge detector (set at 1/2 previous value)
					 6,						// min circle radius (any circles with smaller radius will not be returned)
					 50);						// max circle radius (any circles with larger radius will not be returned)

	for(itrCircles = vecCircles.begin(); itrCircles != vecCircles.end(); itrCircles++) {



		// draw red circle around the detected object
		cv::circle(mRgb,													// draw on original image
				   cv::Point((int)(*itrCircles)[0], (int)(*itrCircles)[1]),		// center point of circle
				   (int)(*itrCircles)[2],										// radius of circle in pixels
				   cv::Scalar(0,0,255),											// draw pure red (remember, its BGR, not RGB)
				   3);


		x_center=(int)(*itrCircles)[0];
		y_center=(int)(*itrCircles)[1];
		r_radius=(int)(*itrCircles)[2];




		if (x_center-r_radius >= 0 && y_center-r_radius >= 0 && x_center+r_radius <= mRgb.cols && y_center+r_radius <=mRgb.rows )
		{

			cv::Rect ROI(x_center-r_radius,y_center-r_radius,r_radius*2,r_radius*2);

			// Crop the full image to that image contained by the rectangle myROI
			croppedImage = rgbcopy(ROI).clone();
			croppedbin = bin(ROI).clone();
			result=extract_number(croppedImage,croppedbin);


			Mat output,outputproj,thin1,thin2,thin3;
			cv::Mat scaledDownImage(scaleimg,scaleimg,CV_8U,cv::Scalar(0));

			cropImageusingprojection(result,outputproj);

			scaleDownImage(outputproj,scaledDownImage);
			thin1=thinning(scaledDownImage);
			// cvtColor(thin1, thin2, CV_GRAY2RGB);
		//	thin1 .copyTo(bin(cv::Rect(0,0,thin1.cols, thin1.rows)));
		//	croppedImage .copyTo(mRgb(cv::Rect(0,0,croppedImage.cols, croppedImage.rows)));



			convert2dmatto1d(thin1,data);

			nnetwork.predict(data, classOut);

			maxValue=classOut.at<float>(0,0);
			for(  index=1;index<CLASSES;index++)
			{   value = classOut.at<float>(0,index);
				if(value>maxValue)
				{   maxValue = value;
					maxIndex=index;
				}
			}

			// printf("  \n  maxValue  %f\n",maxValue);

		 	if(maxValue>0.9)
			{
				switch(maxIndex)
				{
					case 0:countersign20++;countersign30=0;countersign50=0;countersign60=0;countersign70=0;countersign80=0;countersign100=0;countersign120=0;sprintf(text, " ");break;
					case 1:countersign30++;countersign20=0;countersign50=0;countersign60=0;countersign70=0;countersign80=0;countersign100=0;countersign120=0;sprintf(text, " ");break;
					case 2:countersign50++;countersign30=0;countersign20=0;countersign60=0;countersign70=0;countersign80=0;countersign100=0;countersign120=0;sprintf(text, " ");break;
					case 3:countersign60++;countersign30=0;countersign50=0;countersign20=0;countersign70=0;countersign80=0;countersign100=0;countersign120=0;sprintf(text, " ");break;
					case 4:countersign70++;countersign30=0;countersign50=0;countersign60=0;countersign20=0;countersign80=0;countersign100=0;countersign120=0;sprintf(text, " ");break;
					case 5:countersign80++;countersign30=0;countersign50=0;countersign60=0;countersign70=0;countersign20=0;countersign100=0;countersign120=0;sprintf(text, " ");break;
					case 6:countersign100++;countersign30=0;countersign50=0;countersign60=0;countersign70=0;countersign80=0;countersign20=0;countersign120=0;sprintf(text, " ");break;
					case 7:countersign120++;countersign30=0;countersign50=0;countersign60=0;countersign70=0;countersign80=0;countersign100=0;countersign20=0;sprintf(text, " ");break;
					case 8:countersign20=0;countersign30=0;countersign50=0;countersign60=0;countersign70=0;countersign80=0;countersign100=0;countersign120=0;sprintf(text, " ");break;
				}

				// cout<<"countersign20   "<<countersign20<<"countersign30    "<<countersign30<<"countersign50     "<<countersign50<<"countersign60      "<<countersign60<<"countersign70    "<<countersign70<<"countersign80    "<<countersign80<<"countersign100    "<<countersign100<<"countersign120   "<<countersign120<<"\n";
			}
			//  else
			//  countersign20=0;countersign30=0;countersign50=0;countersign60=0;countersign70=0;countersign80=0;countersign100=0;countersign120=0;






			int signthreshold=3;
			if( countersign20>=signthreshold){
				sprintf(text, "sign  %d",20);
				croppedImage .copyTo(mRgb(cv::Rect(0,0,croppedImage.cols, croppedImage.rows)));
				//countersign20=0;
			}
			else if( countersign30>=signthreshold){
				sprintf(text, "sign   %d",30);
				croppedImage .copyTo(mRgb(cv::Rect(0,0,croppedImage.cols, croppedImage.rows)));
			//	countersign30=0;
			}
			else if( countersign50>=signthreshold){
				sprintf(text, "sign  %d",50);
				croppedImage .copyTo(mRgb(cv::Rect(0,0,croppedImage.cols, croppedImage.rows)));
				//countersign50=0;
			}
			else if( countersign60>=signthreshold){
				sprintf(text, "sign  %d",60);
				croppedImage .copyTo(mRgb(cv::Rect(0,0,croppedImage.cols, croppedImage.rows)));
				//countersign60=0;
			}
			else if( countersign70>=signthreshold){
				sprintf(text, "sign  %d",70);
				croppedImage .copyTo(mRgb(cv::Rect(0,0,croppedImage.cols, croppedImage.rows)));
				//countersign70=0;
			}
			else if( countersign80>=signthreshold){
				sprintf(text, "sign  %d",80);
				croppedImage .copyTo(mRgb(cv::Rect(0,0,croppedImage.cols, croppedImage.rows)));
				//countersign80=0;
			}
			else if( countersign100>=signthreshold){
				sprintf(text, "sign  %d",100);
				croppedImage .copyTo(mRgb(cv::Rect(0,0,croppedImage.cols, croppedImage.rows)));
				//countersign100=0;
			}
			else if( countersign120>=signthreshold){
				sprintf(text, "sign  %d",120);
				croppedImage .copyTo(mRgb(cv::Rect(0,0,croppedImage.cols, croppedImage.rows)));
				//countersign120=0;
			}

			cv::putText(mRgb, std::string(text), cv::Point(mRgb.cols/2,32),cv::FONT_HERSHEY_COMPLEX_SMALL, 1, cv::Scalar(255,0,0,255));


		}//if






	}//for




}
}



int valueRGB2HSV(uint8_t bB,uint8_t bG,uint8_t bR,uint8_t  &bH,uint8_t &bS,uint8_t &bV)
{
	float var;
	float fR, fG, fB;
	float fH, fS, fV;
	const float FLOAT_TO_BYTE = 255.0f;
	const float BYTE_TO_FLOAT = 1.0f / FLOAT_TO_BYTE;



	float fDelta;
	float ANGLE_TO_UNIT;
	float fMin, fMax;
	int iMax;
	uchar *pHSV;
	int row ;		// Pixel height.
	int col ; 		// Pixel width.


// Convert from 8-bit integers to floats.
	fR = bR * BYTE_TO_FLOAT;
	fG = bG * BYTE_TO_FLOAT;
	fB = bB * BYTE_TO_FLOAT;

// Convert from RGB to HSV, using float ranges 0.0 to 1.0.

// Get the min and max, but use integer comparisons for slight speedup.
	if (bB < bG) {
		if (bB < bR) {
			fMin = fB;
			if (bR > bG) {
				iMax = bR;
				fMax = fR;
			}
			else {
				iMax = bG;
				fMax = fG;
			}
		}
		else {
			fMin = fR;
			fMax = fG;
			iMax = bG;
		}
	}
	else {
		if (bG < bR) {
			fMin = fG;
			if (bB > bR) {
				fMax = fB;
				iMax = bB;
			}
			else {
				fMax = fR;
				iMax = bR;
			}
		}
		else {
			fMin = fR;
			fMax = fB;
			iMax = bB;
		}
	}
	ANGLE_TO_UNIT = 1.0f;
	fDelta = fMax - fMin;
	fV = fMax;				// Value (Brightness).
	if (iMax != 0) {			// Make sure its not pure black.
		fS = fDelta / fMax;		// Saturation.
		if(fDelta != 0)
			ANGLE_TO_UNIT = 1.0f /(6.0 * fDelta);	// Make the Hues between 0.0 to 1.0 instead of 6.0

		if (iMax == bR) {		// between yellow and magenta.
			fH = (fG - fB) * ANGLE_TO_UNIT;
		}
		else if (iMax == bG) {		// between cyan and yellow.
			fH = (2.0f/6.0f) + ( fB - fR ) * ANGLE_TO_UNIT;
		}
		else {				// between magenta and cyan.
			fH = (4.0f/6.0f) + ( fR - fG ) * ANGLE_TO_UNIT;
		}
// Wrap outlier Hues around the circle.
		if (fH < 0.0f)
			fH += 1.0f;
		if (fH >= 1.0f)
			fH -= 1.0f;
	}
	else {
// color is pure Black.
		fS = 0;
		fH = 0;	// undefined hue
	}
/*	*/	// Convert from floats to 8-bit integers.
	bH = (int)(0.5f + fH * 255.0f);
	bS = (int)(0.5f + fS * 255.0f);
	bV = (int)(0.5f + fV * 255.0f);

// Clip the values to make sure it fits within the 8bits.
	if (bH >255)
		bH = 255;
	if (bH < 0)
		bH = 0;
	if (bS > 255)
		bS = 255;
	if (bS < 0)
		bS = 0;
	if (bV > 255)
		bV = 255;
	if (bV < 0)
		bV = 0;




	return 0;
}


void RGB2HSV(cv::Mat imageRGB,Mat &imageHSV)
{


	float var;
	float fR, fG, fB;
	float fH, fS, fV;
	const float FLOAT_TO_BYTE = 255.0f;
	const float BYTE_TO_FLOAT = 1.0f / FLOAT_TO_BYTE;

	// Create a blank HSV image
	imageHSV=cv::Mat(imageRGB.rows, imageRGB.cols, CV_8UC3);// 8 bit unsigned 0 to 255 3 channel color

	int i,j,bB,bG,bR,bH,bS,bV;
	float fDelta;
	float ANGLE_TO_UNIT;
	float fMin, fMax;
	int iMax;
	uchar *pHSV;
	int row ;		// Pixel height.
	int col ; 		// Pixel width.

	for (  row=0;row<imageRGB.rows; row++) {
		for (  col=0; col<imageRGB.cols; col++) {

			bR =imageRGB.data[ row * imageRGB.cols * 3 + col*3 + 0];// Blue component
			bG =imageRGB.data[ row * imageRGB.cols * 3 + col*3 + 1];// Green component
			bB =imageRGB.data[ row * imageRGB.cols * 3 + col*3 +2];// Red component
			// Convert from 8-bit integers to floats.
			fR = bR * BYTE_TO_FLOAT;
			fG = bG * BYTE_TO_FLOAT;
			fB = bB * BYTE_TO_FLOAT;

			// Convert from RGB to HSV, using float ranges 0.0 to 1.0.

			// Get the min and max, but use integer comparisons for slight speedup.
			if (bB < bG) {
				if (bB < bR) {
					fMin = fB;
					if (bR > bG) {
						iMax = bR;
						fMax = fR;
					}
					else {
						iMax = bG;
						fMax = fG;
					}
				}
				else {
					fMin = fR;
					fMax = fG;
					iMax = bG;
				}
			}
			else {
				if (bG < bR) {
					fMin = fG;
					if (bB > bR) {
						fMax = fB;
						iMax = bB;
					}
					else {
						fMax = fR;
						iMax = bR;
					}
				}
				else {
					fMin = fR;
					fMax = fB;
					iMax = bB;
				}
			}
			ANGLE_TO_UNIT = 1.0f;
			fDelta = fMax - fMin;
			fV = fMax;				// Value (Brightness).
			if (iMax != 0) {			// Make sure its not pure black.
				fS = fDelta / fMax;		// Saturation.
				if(fDelta != 0)
					ANGLE_TO_UNIT = 1.0f /(6.0 * fDelta);	// Make the Hues between 0.0 to 1.0 instead of 6.0

				if (iMax == bR) {		// between yellow and magenta.
					fH = (fG - fB) * ANGLE_TO_UNIT;
				}
				else if (iMax == bG) {		// between cyan and yellow.
					fH = (2.0f/6.0f) + ( fB - fR ) * ANGLE_TO_UNIT;
				}
				else {				// between magenta and cyan.
					fH = (4.0f/6.0f) + ( fR - fG ) * ANGLE_TO_UNIT;
				}
				// Wrap outlier Hues around the circle.
				if (fH < 0.0f)
					fH += 1.0f;
				if (fH >= 1.0f)
					fH -= 1.0f;
			}
			else {
				// color is pure Black.
				fS = 0;
				fH = 0;	// undefined hue
			}

			bH = (int)(0.5f + fH * 255.0f);
			bS = (int)(0.5f + fS * 255.0f);
			bV = (int)(0.5f + fV * 255.0f);

			// Clamp values to 8-bit HSV range between 0 and 255.
			// Clip the values to make sure it fits within the 8bits.
			if (bH >255)
				bH = 255;
			if (bH < 0)
				bH = 0;
			if (bS > 255)
				bS = 255;
			if (bS < 0)
				bS = 0;
			if (bV > 255)
				bV = 255;
			if (bV < 0)
				bV = 0;
			// Set the HSV pixel components.
			imageHSV.data[ row * imageRGB.cols * 3 + col*3 + 0]=bH; // Blue component
			imageHSV.data[ row * imageRGB.cols * 3 + col*3 + 1]=bS; // Green component
			imageHSV.data[ row * imageRGB.cols * 3 + col*3 + 2]=bV; // Red component


		}
	}

	// image after processing

}











cv::Mat HSVImage2Binary(cv::Mat imageHSV)
{

	cv::Mat imageBinary=cv::Mat::zeros(imageHSV.rows, imageHSV.cols, CV_8U);
	int i,j;
	int row=imageHSV.rows;
	int col=imageHSV.cols;
	// call inRange to take original image and turn into processed image
	/*	cv::inRange(imageHSV,				// funcion input
                      cv::Scalar(hMin1,sMin,vMin),		// min filtering value (if greater than or equal to this) (in BGR format)
                      cv::Scalar(hMax1,sMax,vMax),	// max filtering value (and if less than this) (in BGR format)
                      imageBinary);				// function output
      */
	// #pragma omp parallel for \
          shared(row,col,imageHSV,imageBinary) \
           private(i,j )
	for( i=0; i<row; i++){

		for( j=0; j<col; j++){
			if((imageHSV.data[ i * imageHSV.cols * 3 + j*3 + 0]>=hMin1 &&imageHSV.data[ i * imageHSV.cols * 3 + j*3 + 0]<=hMax1)||(imageHSV.data[ i * imageHSV.cols * 3 + j*3 + 0]>=hMin2 &&imageHSV.data[ i * imageHSV.cols * 3 + j*3 + 0]<=hMax2))
			if(imageHSV.data[ i * imageHSV.cols * 3 + j*3 + 1]>=sMin && imageHSV.data[ i * imageHSV.cols * 3 + j*3 +1]<=sMax)
			if(imageHSV.data[ i * imageHSV.cols * 3 + j*3 +2]>=vMin &&imageHSV.data[ i * imageHSV.cols * 3 + j*3 + 2]<=vMax)
				//	printf(" hue = %d sat = %d val = %d \n",three_channels[0].at<uchar>(i,j),three_channels[1].at<uchar>(i,j),three_channels[2].at<uchar>(i,j)); ;
				// printf("%d",1);
				//c.at<int>(i,j)=1;
				//	 imageBinary.at<uchar>(i,j) = 255;
				imageBinary.data[ i * imageBinary.cols  + j ]=255;
			//	printf("%d",0);


			//imageBinary.at<uchar>(i,j) = 0;


			//result.at<int>(i,j)=0;


		}}
	return (imageBinary);
}




Mat extract_number(Mat rgb_img,Mat bin_img)
{

	cv::Mat matone,croppedbin,croppedImage,matzero;
	cv::Mat  result=cv::Mat::zeros(rgb_img.rows, rgb_img.cols, CV_8U);// 8 bit unsigned 0 to 255 3 channel color
	cv::Mat  gray_img=cv::Mat(bin_img.rows, bin_img.cols, CV_8U);// 8 bit unsigned 0 to 255 3 channel color
	int cols=rgb_img.cols,rows=rgb_img.rows;
	int mean=0;
	cv::Mat kernelsmall = cv::Mat::ones(3,3, CV_8U);
	//  	 cv::Mat dialte_img=cv::Mat::zeros(bin_img.rows, bin_img.cols, CV_8U);
	dilate( bin_img, bin_img, kernelsmall,cv::Point(-1,-1),1 );






	int index,row,col;
	// call inRange to take original image and turn into processed image

	/*

      for (  row=1;row<rows; row++)
      {
        for (  col=1; col<cols; col++)
          {

    index=row * cols  + col;
    if((bin_img.data[index]  == 255)|(bin_img.data[index-cols]   == 255) | (bin_img.data[index - 1]  == 255) |  (bin_img.data[index + 1]  == 255)  | (bin_img.data[index+cols]    == 255)|(bin_img.data[index-cols-1])|(bin_img.data[index-cols+1])|(bin_img.data[index+cols+1])|( bin_img.data[index+cols-1] ))

    dialte_img.data[index] = 255;

           else
             dialte_img.data[index] = 0;


       }}


*/



	int bB,bG,bR,val;


	cvtColor(rgb_img, gray_img, CV_RGB2GRAY);
	/*
           // #pragma omp parallel for \
              shared(rgb_pointer,gray_pointer,rows,cols) \
               private(row,col,bB,bG,bR,val )
                for (  row=0;row<rows; row++) {
              for (  col=0; col<cols; col++) {
                          bB  =rgb_img.data[ row * cols * 3 + col*3 + 0];// Blue component
                          bG =rgb_img.data[ row * cols * 3 + col*3 + 1];// Green component
                          bR =rgb_img.data[ row * cols * 3 + col*3 +2];// Red component
                            val=(0.299f*bR)+(0.587f*bG)+(0.114f*bB);
                           //val=(bB+bR+bG)/3;
                      if (val >255)
                          val = 255;
                      if (val < 0)
                          val = 0;
                      gray_img.data[ row * cols + col] = val;

                  }
              }*/

	// imshow("gray",croppedImage);

	cv::Mat maskone = cv::Mat::zeros( cols, rows, CV_8UC1 );
	circle( maskone, cvPoint(cols/2,rows/2), cols/2*0.8, Scalar(255,255,255), -1, 8, 0 ); //-1 means filled
	//cv::imshow("maskone", maskone );

	cv::Mat maskzero( cols, rows, CV_8UC1,255 );
	circle( maskzero, cvPoint(cols/2,rows/2), cols/2*0.8, Scalar(0,0,0), -1, 8, 0 ); //-1 means filled
	//cv::imshow("maskzero", maskzero );

	matone= maskone & gray_img;
	//  croppedImage.copyTo( matone, maskone ); // copy values of img to dst if mask is > 0.
	// imshow("matone",matone);






	//  #pragma omp parallel for \
          shared(matone_pointer,rows,cols) reduction(+:mean) \
           private(row,col)  schedule(static)
	for (  row=0;row<rows; row++) {
		for (  col=0; col<cols; col++) {
			mean+=matone.data[ row * cols + col];

		}
	}


	mean=mean/(( rows/2)*(cols/2)*0.64*3.141); //0.64 =0.8 * 0.8

	gray_img=gray_img | bin_img;
	//imshow("remove red",croppedImage);
	matzero= gray_img | maskzero  ;
	// cv::imshow("matzero", matzero );






	// #pragma omp parallel for \
          shared(result,matzero,mean,rows,cols) \
           private(row,col )

	for (  row=0;row<rows; row++) {
		for (  col=0; col<cols; col++) {
			if (matzero.data[ row * cols  + col] >(mean-10))
				result.data[ row * cols + col] = 0;

			else
				result.data[ row * cols + col] = 255;

		}
	}

	return(result);

}





void cropImageusingprojection(Mat originalImage,Mat &croppedImage)
{
	int cropthreshold=2;
	int row = originalImage.rows;
	int col = originalImage.cols;
	int i,width,height;
	Mat horizontal(col,1,CV_32S);//horizontal histogram
	horizontal = Scalar::all(0);
	Mat vertical(row,1,CV_32S);//vertical histogram
	vertical = Scalar::all(0);

	//  #pragma omp parallel for \
      shared(horizontal,row,col) \
      private(i)
	for(i=0;i<col;i++)
	{
		horizontal.at<int>(i,0)=countNonZero(originalImage(Rect(i,0,1,row)));
	}

	//  #pragma omp parallel for \
      shared(vertical,row,col) \
      private(i)
	for(i=0;i<row;i++)
	{
		vertical.at<int>(i,0) = countNonZero(originalImage(Rect(0,i,col,1)));
	}

	int x1,x2,y1,y2;//t=top r=right b=bottom l=left
	x1=x2=y1=y2=0;

	float suml=0;
	float sumr=0;
	int flag=0;

	/**************************top edge***********************/
	//	#pragma omp parallel for \
          shared(horizontal,row,col) \
          private(i,x1)
	for(i=0;i<col;i++)
	{
		if(horizontal.at<int>(i,0)>cropthreshold)
		{
			x1=i;
			break;
		}
	}

	/*******************bottom edge***********************************/
	//  	 #pragma omp parallel for \
          shared(horizontal,row,col) \
          private(i,x2)
	for(i=col-1;i>=0;i--)
	{
		if(horizontal.at<int>(i,0)>cropthreshold)
		{
			x2=i;
			break;
		}
	}

	/*************************left edge*******************************/
	// 	 #pragma omp parallel for \
          shared(vertical,row,col) \
          private(i,y1)
	for(i=0;i<row;i++)
	{
		if(vertical.at<int>(i,0)>cropthreshold)
		{
			y1=i;
			break;
		}
	}

	/**********************right edge***********************************/
	//	 #pragma omp parallel for \
          shared(vertical,row,col) \
          private(i,y2)
	for(i=row-1;i>=0;i--)
	{
		if(vertical.at<int>(i,0)>cropthreshold)
		{
			y2=i;
			break;
		}
	}
	width = x2-x1+1;
	height = y2-y1+1;

	cv::Mat crop(originalImage,cv::Rect(x1,y1,width,height));
	croppedImage= crop.clone();

}


void thinningIteration(cv::Mat& im, int iter)
{


	cv::Mat marker = cv::Mat::ones(im.size(), CV_8UC1);
	uchar p2,p3,p4,p5,p6,p7,p8,p9;
	int i,j,A,B,m1,m2;

	//    #pragma omp parallel for \
     shared(im,iter,marker) \
       private(i,j,p2,p3,p4,p5,p6,p7,p8,p9,A,B,m1,m2 )
	for (int i = 0; i < im.rows; i++)
	{
		for (int j = 0; j < im.cols; j++)
		{
			if(im.at<uchar>(i, j)==1){
				uchar p2 = im.at<uchar>(i-1, j);
				uchar p3 = im.at<uchar>(i-1, j+1);
				uchar p4 = im.at<uchar>(i, j+1);
				uchar p5 = im.at<uchar>(i+1, j+1);
				uchar p6 = im.at<uchar>(i+1, j);
				uchar p7 = im.at<uchar>(i+1, j-1);
				uchar p8 = im.at<uchar>(i, j-1);
				uchar p9 = im.at<uchar>(i-1, j-1);

				int A  = (p2 == 0 && p3 == 1) + (p3 == 0 && p4 == 1) +
						 (p4 == 0 && p5 == 1) + (p5 == 0 && p6 == 1) +
						 (p6 == 0 && p7 == 1) + (p7 == 0 && p8 == 1) +
						 (p8 == 0 && p9 == 1) + (p9 == 0 && p2 == 1);
				int B  = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
				int m1 = iter == 0 ? (p2 * p4 * p6) : (p2 * p4 * p8);
				int m2 = iter == 0 ? (p4 * p6 * p8) : (p2 * p6 * p8);

				if (A == 1 && (B >= 2 && B <= 6) && m1 == 0 && m2 == 0)
					marker.at<uchar>(i,j) = 0;
			}
		}
	}

	im =im & marker;

}

/**
   * Function for thinning the given binary image with range = 0-255
   *
   *
   */
Mat thinning(Mat im)
{

	int rows = im.rows;
	int cols = im.cols;
	//  im /= 255;

	Mat result=Mat(rows, cols, CV_8U);

	/// pad source

	Mat p_enlarged_src =Mat::zeros(rows + 2,  cols + 2, CV_8U);

	for(int i = 0; i < rows; i++) {
		for(int j = 0; j < cols; j++) {

			if(im.data[i*cols+j]>=20)
				p_enlarged_src.data[(i+1)*(cols+2)+j+1]=1;
			else
				p_enlarged_src.data[(i+1)*(cols+2)+j+1]=0;
			/*      if (im.at<float>(i, j) >= 20.0f) {
                              p_enlarged_src.at<float>( i+1, j+1) = 255.0f;
                      }
                      else
                              p_enlarged_src.at<float>( i+1, j+1) = 0.0f; */
		}
	}
	//  cv::imshow("p_enlarged_src ",p_enlarged_src);


	cv::Mat prev = cv::Mat::zeros(rows + 2, cols + 2, CV_8UC1);
	cv::Mat diff;

	do
	{
		//		cout<<"pause ";
		//cin>>pause;
		// printdos(p_enlarged_src);

		thinningIteration(p_enlarged_src, 0);
		thinningIteration(p_enlarged_src, 1);

		cv::absdiff(p_enlarged_src, prev, diff); //The function calculates absolute difference between two arrays. C = abs(A-B) is equivalent to absdiff(A, B, C)
		p_enlarged_src.copyTo(prev);//prev=im




	}
	while (cv::countNonZero(diff) > 0);//The function returns the number of non-zero elements in src

	for(int i = 0; i < rows; i++) {
		for(int j = 0; j < cols; j++) {
			result.data[i*cols+j]=p_enlarged_src.data[(i+1)*(cols+2)+j+1];
			//   im.at<float>(i, j)=p_enlarged_src.at<float>( i+1, j+1);
		}}

	result *= 255;
	return(result);
}




void scaleDownImage(cv::Mat &originalImg,cv::Mat &scaledDownImage )
{
	for(int x=0;x<scaleimg;x++)
	{
		for(int y=0;y<scaleimg ;y++)
		{
			int yd =ceil((float)(y*originalImg.cols/scaleimg));
			int xd = ceil((float)(x*originalImg.rows/scaleimg));
			scaledDownImage.at<uchar>(x,y) = originalImg.at<uchar>(xd,yd);

		}
	}
}


void convert2dmatto1d(cv::Mat &originalImg,cv::Mat &outputImg )
{
	int i =0,x,y;
	//#pragma omp parallel for \
         shared(outputImg,originalImg) \
           private(x,y )
	for(int x=0;x<scaleimg;x++)
	{
		for(int y=0;y<scaleimg;y++)
		{
			outputImg.at<float>(0,x*scaleimg+y)=(originalImg.at<uchar>(x,y)==255)?1:0;


		}

	}
}
/*
void toGray(Mat &img,Mat &mGray)
{


 Mat rgbcopy;
  img.copyTo(rgbcopy);

	std::vector<cv::Vec3f> vecCircles;				// 3 element vector of floats, this will be the pass by reference output of HoughCircles()
	std::vector<cv::Vec3f>::iterator itrCircles;	// iterator for the circles vector

	Mat hsv;
    cvtColor(img, hsv, CV_RGB2HSV); // Assuming RGBA input

  //   cv::inRange(hsv,cv::Scalar(0,60,60),cv::Scalar(20,255,255),mGray);





 cv::Mat bin_img=cv::Mat::zeros(hsv.rows, hsv.cols, CV_8U);
	int i,j;
	 int row=hsv.rows;
    int col=hsv.cols;

	for( i=0; i<row; i++){

    for( j=0; j<col; j++){
			  if((hsv.data[ i * hsv.cols * 3 + j*3 + 0]>=hMin1 &&hsv.data[ i * hsv.cols * 3 + j*3 + 0]<=hMax1)||(hsv.data[ i * hsv.cols * 3 + j*3 + 0]>=hMin2 &&hsv.data[ i * hsv.cols * 3 + j*3 + 0]<=hMax2))
				if(hsv.data[ i * hsv.cols * 3 + j*3 + 1]>=sMin && hsv.data[ i * hsv.cols * 3 + j*3 +1]<=sMax)
					if(hsv.data[ i * hsv.cols * 3 + j*3 +2]>=vMin &&hsv.data[ i * hsv.cols * 3 + j*3 + 2]<=vMax)

						bin_img.data[ i * bin_img.cols  + j ]=255;



	}}


	cv::GaussianBlur(bin_img,
			bin_img,
	cv::Size(3,3),
	1.5);

	cv::HoughCircles(bin_img,				// input image
					 vecCircles,				// function output (must be a standard template library vector
					 CV_HOUGH_GRADIENT,			// two-pass algorithm for detecting circles, this is the only choice available
					 2,							// size of image / this value = "accumulator resolution", i.e. accum res = size of image / 2
					 bin_img.rows / 4,		// min distance in pixels between the centers of the detected circles
					 100,						// high threshold of Canny edge detector (called by cvHoughCircles)
					 50,						// low threshold of Canny edge detector (set at 1/2 previous value)
					 6,						// min circle radius (any circles with smaller radius will not be returned)
					 200);						// max circle radius (any circles with larger radius will not be returned)

	for(itrCircles = vecCircles.begin(); itrCircles != vecCircles.end(); itrCircles++) {



											// draw red circle around the detected object
		cv::circle(img,													// draw on original image
				   cv::Point((int)(*itrCircles)[0], (int)(*itrCircles)[1]),		// center point of circle
				   (int)(*itrCircles)[2],										// radius of circle in pixels
				   cv::Scalar(0,0,255),											// draw pure red (remember, its BGR, not RGB)
				   3);



	 	 x_center=(int)(*itrCircles)[0];
				 y_center=(int)(*itrCircles)[1];
				 r_radius=(int)(*itrCircles)[2];


  if (x_center-r_radius >= 0 && y_center-r_radius >= 0 && x_center+r_radius <= img.cols && y_center+r_radius <=img.rows )
		{

  cv::Rect ROI(x_center-r_radius,y_center-r_radius,r_radius*2,r_radius*2);

		 			// Crop the full image to that image contained by the rectangle myROI
 croppedImage = rgbcopy(ROI).clone();
 croppedbin = bin_img(ROI).clone();

 cv::Mat  result=cv::Mat::zeros(croppedImage.rows, croppedImage.cols, CV_8U);// 8 bit unsigned 0 to 255 3 channel color
cv::Mat  gray_img=cv::Mat(croppedImage.rows, croppedImage.cols, CV_8U);// 8 bit unsigned 0 to 255 3 channel color
 int cols=croppedImage.cols,rows=croppedImage.rows;
  int mean=0;
 cv::Mat kernelsmall = cv::Mat::ones(2, 2, CV_8U);
 cv::Mat dialte_img=cv::Mat::zeros(bin_img.rows, bin_img.cols, CV_8U);
    dilate( croppedbin, croppedbin, kernelsmall,cv::Point(-1,-1),1 );
img=croppedbin;

/*
 	int index,row,col;
 											// call inRange to take original image and turn into processed image

  int bB,bG,bR,val;



  	cvtColor(croppedImage, gray_img, CV_RGB2GRAY); // Assuming RGBA input

   // imshow("gray",croppedImage);

 cv::Mat maskone = cv::Mat::zeros( cols, rows, CV_8UC1 );
 circle( maskone, cvPoint(cols/2,rows/2), cols/2*0.8, Scalar(255,255,255), -1, 8, 0 ); //-1 means filled
 //cv::imshow("maskone", maskone );

 cv::Mat maskzero( cols, rows, CV_8UC1,255 );
 circle( maskzero, cvPoint(cols/2,rows/2), cols/2*0.8, Scalar(0,0,0), -1, 8, 0 ); //-1 means filled
 //cv::imshow("maskzero", maskzero );

 matone= maskone & gray_img;
  //  croppedImage.copyTo( matone, maskone ); // copy values of img to dst if mask is > 0.
    // imshow("matone",matone);






 //  #pragma omp parallel for \
     shared(matone_pointer,rows,cols) reduction(+:mean) \
      private(row,col)  schedule(static)
  	for (  row=0;row<rows; row++) {
 	for (  col=0; col<cols; col++) {
  mean+=matone.data[ row * cols + col];

 		}
 	}


 	 mean=mean/(( rows/2)*(cols/2)*0.64*3.141); //0.64 =0.8 * 0.8

  gray_img=gray_img | dialte_img;
 //imshow("remove red",croppedImage);
 matzero= gray_img | maskzero  ;
    // cv::imshow("matzero", matzero );






  // #pragma omp parallel for \
     shared(result,matzero,mean,rows,cols) \
      private(row,col )

  	for (  row=0;row<rows; row++) {
 	for (  col=0; col<cols; col++) {
  			if (matzero.data[ row * cols  + col] >(mean-10))
 				result.data[ row * cols + col] = 0;

 			 else
 				result.data[ row * cols + col] = 255;

 		}
 	}
//cropImageusingprojection(result,outputproj);
//scaleDownImage(outputproj,scaledDownImage);
//thin1=thinning(scaledDownImage);


		}








	}	// end for


}
*/

