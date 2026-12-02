LOCAL_PATH := $(call my-dir)

include $(CLEAR_VARS)

include C:\Users\Raya\Desktop\opencv-3.4.0-android-sdk\OpenCV-android-sdk\sdk\native\jni\OpenCV.mk

LOCAL_MODULE    := mixed_sample
LOCAL_SRC_FILES := jni_part.cpp
LOCAL_LDLIBS +=  -llog -ldl

include $(BUILD_SHARED_LIBRARY)
