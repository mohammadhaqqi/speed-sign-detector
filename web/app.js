import { MLP } from './mlp.js';
import { SpeedSignPipeline } from './pipeline.js';

const OPENCV_URL = 'https://docs.opencv.org/4.10.0/opencv.js';
const MAX_SIDE = 640; // the detector's radius limits (6..50 px) were tuned for ~640x480 frames

const $ = (id) => document.getElementById(id);
const video = $('video'), frame = $('frame'), view = $('view');
const frameCtx = frame.getContext('2d', { willReadFrequently: true });
const viewCtx = view.getContext('2d');
const status = (text) => { $('status').textContent = text; };

let cv, pipeline, stream = null, running = false;

function loadOpenCv() {
  return new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = OPENCV_URL;
    script.async = true;
    script.onerror = () => reject(new Error('تعذّر تحميل OpenCV.js'));
    // The Emscripten module has its own then() that resolves to itself, so never await it or pass it to
    // resolve() directly (that loops forever): wait for the runtime, then resolve with a plain wrapper.
    script.onload = () => {
      const lib = window.cv;
      if (lib instanceof Promise) { lib.then((m) => resolve({ lib: m }), reject); return; }
      if (lib.Mat) { resolve({ lib }); return; }
      lib.onRuntimeInitialized = () => resolve({ lib });
    };
    document.head.appendChild(script);
  });
}

async function init() {
  try {
    const [{ lib }, xml] = await Promise.all([
      loadOpenCv(),
      fetch('40.xml').then((r) => { if (!r.ok) throw new Error('تعذّر تحميل 40.xml'); return r.text(); }),
    ]);
    cv = lib;
    pipeline = new SpeedSignPipeline(cv, MLP.parse(xml));
    $('camera').disabled = false;
    status('جاهز');
  } catch (err) {
    status(`خطأ: ${err.message}`);
    console.error(err);
  }
}

function fitSize(w, h) {
  const s = Math.min(1, MAX_SIDE / Math.max(w, h));
  return [Math.round(w * s), Math.round(h * s)];
}

function showView() {
  $('start').style.display = 'none';
  view.style.display = 'block';
  $('toolbar').style.display = 'flex';
}

// Runs the detector on whatever is currently drawn on the frame canvas and draws the result.
function processFrame() {
  const { width, height } = frame;
  const src = cv.matFromImageData(frameCtx.getImageData(0, 0, width, height));
  let result;
  try { result = pipeline.process(src); } finally { src.delete(); }

  if (view.width !== width || view.height !== height) { view.width = width; view.height = height; }
  viewCtx.drawImage(frame, 0, 0);

  viewCtx.lineWidth = 3;
  viewCtx.strokeStyle = '#ff2020';
  viewCtx.fillStyle = '#ffffff';
  viewCtx.font = 'bold 14px sans-serif';
  for (const c of result.circles) {
    viewCtx.beginPath();
    viewCtx.arc(c.x, c.y, c.r, 0, Math.PI * 2);
    viewCtx.stroke();
    if (c.label !== null) viewCtx.fillText(`${c.label} ${c.confidence.toFixed(2)}`, c.x - c.r, c.y + c.r + 16);
  }
  if (result.crop) {
    const { x, y, size } = result.crop;
    viewCtx.drawImage(frame, x, y, size, size, 0, 0, size, size);
  }

  const badge = $('badge');
  badge.textContent = result.speed || '';
  badge.style.display = result.speed ? 'flex' : 'none';
  return result;
}

function loop() {
  if (!running) return;
  if (video.readyState >= 2 && video.videoWidth) {
    const [w, h] = fitSize(video.videoWidth, video.videoHeight);
    if (frame.width !== w || frame.height !== h) { frame.width = w; frame.height = h; }
    frameCtx.drawImage(video, 0, 0, w, h);
    processFrame();
  }
  requestAnimationFrame(loop);
}

async function startCamera() {
  try {
    status('جارٍ تشغيل الكاميرا…');
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 640 }, height: { ideal: 480 } },
    });
    video.srcObject = stream;
    await video.play();
    pipeline.reset();
    showView();
    status('وجّه الكاميرا نحو إشارة حد السرعة');
    running = true;
    requestAnimationFrame(loop);
  } catch (err) {
    status(err.name === 'NotAllowedError'
      ? 'لا يوجد إذن للكاميرا. فعّله من Settings → Safari → Camera'
      : `تعذّر تشغيل الكاميرا: ${err.message}`);
    console.error(err);
  }
}

function stopCamera() {
  running = false;
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
}

async function processPhoto(file) {
  if (!file || !pipeline) return;
  stopCamera();
  const bitmap = await createImageBitmap(file);
  const [w, h] = fitSize(bitmap.width, bitmap.height);
  frame.width = w; frame.height = h;
  frameCtx.drawImage(bitmap, 0, 0, w, h);
  showView();
  // A still photo is the same frame repeated: run it enough times to pass the 3-frame confirmation.
  pipeline.reset();
  let result;
  for (let i = 0; i < 3; i++) result = processFrame();
  const guesses = result.circles.filter((c) => c.label !== null)
    .map((c) => `${c.label === 'none' ? 'ليست إشارة' : c.label} (${c.confidence.toFixed(2)})`);
  status(result.circles.length
    ? `دوائر: ${result.circles.length} — ${guesses.join('، ') || 'خارج حدود الصورة'}`
    : 'لم يتم العثور على دائرة حمراء');
}

$('camera').addEventListener('click', startCamera);
$('stop').addEventListener('click', () => { stopCamera(); location.reload(); });
$('photo').addEventListener('change', (e) => { processPhoto(e.target.files[0]); e.target.value = ''; });

// Exposed for debugging from the browser console.
window.speedSign = { processFrame, get pipeline() { return pipeline; }, frame, frameCtx };

init();
