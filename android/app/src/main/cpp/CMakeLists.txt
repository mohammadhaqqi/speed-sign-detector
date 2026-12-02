cmake_minimum_required(VERSION 3.22.1)
project(speedsign CXX)

# The detection pipeline is shared with the iOS app.
set(SHARED_CORE ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../ios/SpeedSign/Core)

# OpenCV comes from the org.opencv:opencv AAR through Prefab (package "OpenCV", module "opencv_java4").
find_package(OpenCV CONFIG QUIET)
if(NOT OpenCV_FOUND)
    find_package(opencv CONFIG REQUIRED)
endif()
if(TARGET OpenCV::opencv_java4)
    set(OPENCV_TARGET OpenCV::opencv_java4)
else()
    set(OPENCV_TARGET opencv::opencv_java4)
endif()

add_library(speedsign SHARED
    native-lib.cpp
    ${SHARED_CORE}/SpeedSignPipeline.cpp)

target_include_directories(speedsign PRIVATE ${SHARED_CORE})
target_link_libraries(speedsign ${OPENCV_TARGET} log)
