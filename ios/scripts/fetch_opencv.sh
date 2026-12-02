#!/bin/sh
# Downloads the official OpenCV iOS framework into ios/Frameworks/opencv2.framework.
set -eu

VERSION="${OPENCV_VERSION:-4.10.0}"
SHA256="${OPENCV_SHA256:-cbd21c62a4cfdd4cfe7e69c8601d23976e2d2bd05a912d0759debb3052c257db}"
URL="https://github.com/opencv/opencv/releases/download/${VERSION}/opencv-${VERSION}-ios-framework.zip"

cd "$(dirname "$0")/.."
if [ -d Frameworks/opencv2.framework ]; then
  echo "Frameworks/opencv2.framework already present"
  exit 0
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo "Downloading $URL"
curl -fL --retry 3 -o "$WORK/opencv.zip" "$URL"
if [ -n "$SHA256" ]; then
  echo "$SHA256  $WORK/opencv.zip" | shasum -a 256 -c -
fi
unzip -q "$WORK/opencv.zip" -d "$WORK/unzipped"

mkdir -p Frameworks
FRAMEWORK="$(find "$WORK/unzipped" -type d -name opencv2.framework -not -path '*simulator*' | head -n 1)"
if [ -z "$FRAMEWORK" ]; then
  echo "opencv2.framework not found in the archive" >&2
  exit 1
fi
cp -R "$FRAMEWORK" Frameworks/
echo "Installed $(basename "$FRAMEWORK") from $FRAMEWORK"
