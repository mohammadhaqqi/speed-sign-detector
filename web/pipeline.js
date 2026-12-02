// Speed-limit sign detection — JavaScript port of jni_part.cpp / SpeedSignPipeline.cpp.
// Frame-level steps (colour conversion, blur, Hough circles) use OpenCV.js;
// the small per-sign steps run on plain typed arrays.

const SCALE = 40;                                // digits are resized to 40x40
const SPEEDS = [20, 30, 50, 60, 70, 80, 100, 120]; // network classes 0..7, class 8 = "not a sign"
const SIGN_THRESHOLD = 3;                        // consecutive confident frames
const MIN_CONFIDENCE = 0.9;

// Red in OpenCV HSV (8-bit hue 0..179 wraps around at both ends).
const H1 = [0, 10], H2 = [166, 179], S = [60, 255], V = [60, 255];

function redMask(hsv, n) {
  const mask = new Uint8Array(n);
  for (let p = 0, q = 0; p < n; p++, q += 3) {
    const h = hsv[q], s = hsv[q + 1], v = hsv[q + 2];
    if (((h >= H1[0] && h <= H1[1]) || (h >= H2[0] && h <= H2[1])) &&
        s >= S[0] && s <= S[1] && v >= V[0] && v <= V[1]) mask[p] = 255;
  }
  return mask;
}

function cropSquare(src, width, channels, x0, y0, size) {
  const out = new Uint8Array(size * size * channels);
  for (let y = 0; y < size; y++) {
    const from = ((y0 + y) * width + x0) * channels;
    out.set(src.subarray(from, from + size * channels), y * size * channels);
  }
  return out;
}

function dilate3x3(img, n) {
  const out = new Uint8Array(n * n);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      let m = 0;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const yy = y + dy, xx = x + dx;
          if (yy >= 0 && yy < n && xx >= 0 && xx < n && img[yy * n + xx] > m) m = img[yy * n + xx];
        }
      out[y * n + x] = m;
    }
  return out;
}

// Keeps the dark pixels (the digits) inside 80% of the sign's circle.
function extractNumber(rgb, bin, n) {
  bin = dilate3x3(bin, n);
  const half = Math.floor(n / 2);
  const r = Math.trunc(half * 0.8);
  const inside = (x, y) => (x - half) ** 2 + (y - half) ** 2 <= r * r;

  const gray = new Uint8Array(n * n);
  let sum = 0;
  for (let p = 0; p < n * n; p++) {
    // Same fixed-point weights as cv::cvtColor(RGB2GRAY).
    gray[p] = (rgb[3 * p] * 4899 + rgb[3 * p + 1] * 9617 + rgb[3 * p + 2] * 1868 + 8192) >> 14;
    if (inside(p % n, Math.floor(p / n))) sum += gray[p];
  }
  const mean = Math.trunc(sum / (half * half * 0.64 * 3.141));

  const result = new Uint8Array(n * n);
  for (let p = 0; p < n * n; p++) {
    const masked = inside(p % n, Math.floor(p / n)) ? (gray[p] | bin[p]) : 255;
    result[p] = masked <= mean - 10 ? 255 : 0;
  }
  return result;
}

// Crops to the bounding box of rows/columns holding more than 2 white pixels.
function cropByProjection(img, n) {
  const colCount = new Int32Array(n), rowCount = new Int32Array(n);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++)
      if (img[y * n + x]) { colCount[x]++; rowCount[y]++; }

  const first = (a) => { const i = a.findIndex((c) => c > 2); return i < 0 ? 0 : i; };
  const last = (a) => { for (let i = a.length - 1; i >= 0; i--) if (a[i] > 2) return i; return 0; };
  const x1 = first(colCount), x2 = last(colCount), y1 = first(rowCount), y2 = last(rowCount);
  const w = x2 - x1 + 1, h = y2 - y1 + 1;

  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) out[y * w + x] = img[(y1 + y) * n + x1 + x];
  return { data: out, width: w, height: h };
}

// Nearest-neighbour downscale to 40x40, same sampling as the original.
function scaleDown({ data, width, height }) {
  const out = new Uint8Array(SCALE * SCALE);
  for (let x = 0; x < SCALE; x++)
    for (let y = 0; y < SCALE; y++)
      out[x * SCALE + y] = data[Math.floor((x * height) / SCALE) * width + Math.floor((y * width) / SCALE)];
  return out;
}

// Zhang-Suen thinning on a 40x40 image. Returns 0/1 values.
function thinning(img) {
  const W = SCALE + 2;
  let im = new Uint8Array(W * W);
  for (let y = 0; y < SCALE; y++)
    for (let x = 0; x < SCALE; x++) im[(y + 1) * W + x + 1] = img[y * SCALE + x] >= 20 ? 1 : 0;

  const pass = (iter) => {
    const remove = [];
    for (let i = 1; i < W - 1; i++)
      for (let j = 1; j < W - 1; j++) {
        if (im[i * W + j] !== 1) continue;
        const p2 = im[(i - 1) * W + j], p3 = im[(i - 1) * W + j + 1], p4 = im[i * W + j + 1];
        const p5 = im[(i + 1) * W + j + 1], p6 = im[(i + 1) * W + j], p7 = im[(i + 1) * W + j - 1];
        const p8 = im[i * W + j - 1], p9 = im[(i - 1) * W + j - 1];
        const A = (p2 === 0 && p3 === 1) + (p3 === 0 && p4 === 1) + (p4 === 0 && p5 === 1) +
                  (p5 === 0 && p6 === 1) + (p6 === 0 && p7 === 1) + (p7 === 0 && p8 === 1) +
                  (p8 === 0 && p9 === 1) + (p9 === 0 && p2 === 1);
        const B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
        const m1 = iter === 0 ? p2 * p4 * p6 : p2 * p4 * p8;
        const m2 = iter === 0 ? p4 * p6 * p8 : p2 * p6 * p8;
        if (A === 1 && B >= 2 && B <= 6 && m1 === 0 && m2 === 0) remove.push(i * W + j);
      }
    remove.forEach((k) => { im[k] = 0; });
    return remove.length;
  };
  while (pass(0) + pass(1) > 0) { /* repeat until nothing changes */ }

  const out = new Uint8Array(SCALE * SCALE);
  for (let y = 0; y < SCALE; y++)
    for (let x = 0; x < SCALE; x++) out[y * SCALE + x] = im[(y + 1) * W + x + 1];
  return out;
}

export class SpeedSignPipeline {
  constructor(cv, mlp) {
    this.cv = cv;
    this.mlp = mlp;
    this.reset();
  }

  reset() {
    this.counters = new Array(8).fill(0);
    this.currentSpeed = 0;
  }

  // rgba: cv.Mat CV_8UC4. Returns what to draw:
  //   circles [{x, y, r, label, confidence}], crop {x, y, size} of the confirmed sign, speed (0 = none).
  process(rgba) {
    const cv = this.cv;
    const rgb = new cv.Mat(), hsv = new cv.Mat(), bin = new cv.Mat(), found = new cv.Mat();
    try {
      cv.cvtColor(rgba, rgb, cv.COLOR_RGBA2RGB);
      cv.cvtColor(rgb, hsv, cv.COLOR_RGB2HSV);
      const { rows, cols } = rgb;

      const mask = redMask(hsv.data, rows * cols);
      bin.create(rows, cols, cv.CV_8UC1);
      bin.data.set(mask);
      cv.GaussianBlur(bin, bin, new cv.Size(5, 5), 1.5, 0, cv.BORDER_DEFAULT);
      cv.HoughCircles(bin, found, cv.HOUGH_GRADIENT, 2, Math.floor(rows / 4), 100, 50, 6, 50);

      const circles = [];
      let crop = null;
      for (let k = 0; k < found.cols; k++) {
        const x = Math.round(found.data32F[3 * k]);
        const y = Math.round(found.data32F[3 * k + 1]);
        const r = Math.round(found.data32F[3 * k + 2]);
        const circle = { x, y, r, label: null, confidence: 0 };
        circles.push(circle);
        if (r <= 0 || x - r < 0 || y - r < 0 || x + r > cols || y + r > rows) continue;

        const n = 2 * r;
        const signRgb = cropSquare(rgb.data, cols, 3, x - r, y - r, n);
        const signBin = cropSquare(bin.data, cols, 1, x - r, y - r, n);
        const digits = thinning(scaleDown(cropByProjection(extractNumber(signRgb, signBin, n), n)));

        const out = this.mlp.predict(digits);
        let best = 0;
        for (let i = 1; i < out.length; i++) if (out[i] > out[best]) best = i;
        circle.label = best < 8 ? SPEEDS[best] : 'none';
        circle.confidence = out[best];

        if (out[best] > MIN_CONFIDENCE) {
          const previous = best < 8 ? this.counters[best] : 0;
          this.counters.fill(0);
          if (best < 8) this.counters[best] = previous + 1;
          this.currentSpeed = 0;
        }
        const confirmed = this.counters.findIndex((c) => c >= SIGN_THRESHOLD);
        if (confirmed >= 0) {
          this.currentSpeed = SPEEDS[confirmed];
          crop = { x: x - r, y: y - r, size: n };
        }
      }
      return { circles, crop, speed: this.currentSpeed };
    } finally {
      rgb.delete(); hsv.delete(); bin.delete(); found.delete();
    }
  }
}
