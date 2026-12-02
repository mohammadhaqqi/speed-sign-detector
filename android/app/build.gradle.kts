plugins {
    id("com.android.application")
}

android {
    namespace = "org.example.speedsign"
    compileSdk = 35

    defaultConfig {
        applicationId = "org.example.speedsign"
        minSdk = 24
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"

        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a")
        }
        externalNativeBuild {
            cmake {
                // libopencv_java4.so from the OpenCV AAR is built against the shared C++ runtime.
                arguments += "-DANDROID_STL=c++_shared"
                cppFlags += "-std=c++17"
            }
        }
    }

    // A fixed debug key so new builds install over old ones without uninstalling first.
    signingConfigs {
        getByName("debug") {
            storeFile = file("debug.keystore")
            storePassword = "android"
            keyAlias = "androiddebugkey"
            keyPassword = "android"
        }
    }

    buildFeatures {
        prefab = true
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    sourceSets {
        getByName("main") {
            // Same neural-network model as the iOS and web versions (40.xml).
            assets.srcDirs("../../ios/SpeedSign/Resources")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation("org.opencv:opencv:4.10.0")
}
