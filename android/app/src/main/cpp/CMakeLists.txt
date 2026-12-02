cmake_minimum_required(VERSION 3.22.1)
project(speedsign CXX)

# The detection pipeline is shared with the iOS app.
set(SHARED_CORE ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../ios/SpeedSign/Core)

# OpenCV comes from the org.opencv:opencv AAR through Prefab (package "opencv", module "opencv_java4").
find_package(opencv REQUIRED CONFIG)

add_library(speedsign SHARED
    native-lib.cpp
    ${SHARED_CORE}/SpeedSignPipeline.cpp)

target_include_directories(speedsign PRIVATE ${SHARED_CORE})
target_link_libraries(speedsign opencv::opencv_java4 log)
