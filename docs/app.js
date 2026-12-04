// DersNabzı — tarayıcıda gerçek zamanlı ilgi / kafa karışıklığı ölçümü
import { FaceDetector, ObjectDetector, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import { buildReportHTML } from "./report.js?v=11";
import { openMini, closeMini, updateMini, miniSupported, miniOpen } from "./mini.js?v=11";

const EMO = ["Kızgın", "İğrenme", "Korku", "Mutlu", "Üzgün", "Şaşkın", "Nötr"];
const [ANG, DIS, FEA, HAP, SAD, SUR, NEU] = [0, 1, 2, 3, 4, 5, 6];
const INFER_INTERVAL_MS = 180;   // ~5-6 analiz/sn
const SAMPLE_MS = 1000;          // zaman çizelgesine saniyede bir nokta
const COLORS = { ink: "#1F3B8C", red: "#C2362B", grid: "#DCE4EE", gridStrong: "#C3D0DF", graphite: "#2F343A", soft: "#6A727C", margin: "#E8A5A0" };

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay"), octx = overlay.getContext("2d");
const tl = $("timeline"), tctx = tl.getContext("2d");
const startBtn = $("startBtn"), stopBtn = $("stopBtn"), fileInput = $("fileInput");

let detector, phoneDetector, session;
let lastPhones = [];   // son telefon tespitleri (her 2 analizde bir güncellenir)
let frameNo = 0;
let running = false, stream = null, startTime = 0, lastInfer = 0, lastSample = 0;
let frameTimes = [];
let smooth = { interest: null, confusion: null, probs: null };
let acc = { interest: [], confusion: [], faces: [], looking: [], phone: [] }; // son saniyenin ham değerleri
let samples = [];      // {t, interest, confusion, faces, topic}
let topics = [];       // {name, start}
let notes = [];        // {t, kind, text}
let lastNoteT = { confusion: -999, interest: -999, phone: -999 };
let currentTopic = "Genel";
// Rapor için oturum geneli birikimler
let sessionEmo = new Array(7).fill(0), lookSum = 0, lookTotal = 0, maxFaces = 0;
let sessionDate = new Date(), lastSummary = "", modelAcc = null;

// ---------- Yükleme ----------
async function init() {
  buildEmotionList();
  drawTimeline();
  loadMetrics();
  try {
    const fileset = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
    detector = await FaceDetector.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite" },
      runningMode: "IMAGE",
      minDetectionConfidence: 0.5,
    });
    try {
      // COCO üzerinde eğitilmiş EfficientDet-Lite0: yalnızca "cell phone" sınıfı
      phoneDetector = await ObjectDetector.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite" },
        runningMode: "IMAGE",
        scoreThreshold: 0.3,
        maxResults: 6,
        categoryAllowlist: ["cell phone"],
      });
    } catch (e) { console.warn("Telefon dedektörü yüklenemedi", e); }
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    session = await ort.InferenceSession.create("model/derscan_emotion.onnx?v=11", { executionProviders: ["wasm"] });
    startBtn.disabled = false;
    startBtn.textContent = "Başlat";
  } catch (e) {
    console.error(e);
    startBtn.textContent = "Model yüklenemedi";
    $("stageEmpty").querySelector(".big").textContent = "Modeller yüklenemedi. İnternet bağlantınızı kontrol edip sayfayı yenileyin.";
  }
}

function buildEmotionList() {
  $("emoList").innerHTML = EMO.map((n, i) => `<li><span>${n}</span><span class="eb"><i id="eb${i}" style="width:0"></i></span><span id="ev${i}">–</span></li>`).join("");
}

// ---------- Kaynak ----------
document.querySelectorAll('input[name="src"]').forEach((r) => r.addEventListener("change", () => {
  if (r.checked && r.value === "file") fileInput.click();
}));
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) startBtn.textContent = "Videoyu analiz et";
});

startBtn.addEventListener("click", start);
stopBtn.addEventListener("click", () => stop(true));

async function start() {
  const src = document.querySelector('input[name="src"]:checked').value;
  try {
    if (src === "camera") {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
      video.srcObject = stream;
    } else if (src === "screen") {
      stream = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 10 }, audio: false });
      video.srcObject = stream;
      stream.getVideoTracks()[0].addEventListener("ended", () => stop(true));
    } else {
      const f = fileInput.files[0];
      if (!f) { fileInput.click(); return; }
      video.srcObject = null;
      video.src = URL.createObjectURL(f);
      video.onended = () => stop(true);
    }
  } catch (e) {
    alert(src === "camera" ? "Kameraya erişilemedi. Tarayıcının kamera iznini açıp tekrar deneyin." : "Ekran paylaşımı başlatılamadı. Paylaşılacak pencereyi seçip tekrar deneyin.");
    return;
  }
  await video.play();
  mode = src;
  resetSession();
  running = true;
  $("stageEmpty").hidden = true;
  $("report").hidden = true;
  $("peopleWrap").hidden = true; $("peopleBtn").textContent = "Tabloyu göster"; $("peopleBtn").setAttribute("aria-expanded", "false");
  startBtn.hidden = true;
  stopBtn.hidden = false;
  $("miniBtn").hidden = !miniSupported();
  requestAnimationFrame(loop);
}
let mode = "camera";

function resetSession() {
  startTime = performance.now();
  samples = []; notes = []; topics = [{ name: currentTopic, start: 0 }];
  lastNoteT = { confusion: -999, interest: -999, phone: -999 };
  smooth = { interest: null, confusion: null, probs: null };
  acc = { interest: [], confusion: [], faces: [], looking: [], phone: [] };
  lastPhones = []; frameNo = 0; tracks = []; nextId = 1; lastAnalysisT = 0;
  sessionEmo = new Array(7).fill(0); lookSum = 0; lookTotal = 0; maxFaces = 0; sessionDate = new Date();
}

function stop(showReport) {
  running = false;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.pause();
  octx.clearRect(0, 0, overlay.width, overlay.height);
  startBtn.hidden = false; stopBtn.hidden = true;
  $("miniBtn").hidden = true; closeMini();
  startBtn.textContent = "Yeni oturum başlat";
  if (showReport && samples.length > 2) buildReport();
}

// ---------- Konu ----------
$("topicForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const name = $("topicInput").value.trim();
  if (!name) return;
  currentTopic = name;
  $("topicInput").value = "";
  $("topicInput").placeholder = `Şu an: ${name}`;
  if (running) topics.push({ name, start: elapsedSec() });
  else topics = [{ name, start: 0 }];
  drawTimeline();
});

const elapsedSec = () => (performance.now() - startTime) / 1000;

// ---------- Ana döngü ----------
// Analiz adımı. Sekme önplandayken requestAnimationFrame, arka plandayken (öğretmen slaytlara
// geçtiğinde) bir Web Worker zamanlayıcısı tarafından çağrılır; tarayıcı arka plan sekmelerinde
// requestAnimationFrame'i durdurduğu için mini gösterge aksi hâlde donardı.
let busy = false;
async function tick(now) {
  if (!running || busy) return;
  busy = true;
  try {
    if (now - lastInfer >= INFER_INTERVAL_MS && video.readyState >= 2) {
      lastInfer = now;
      await analyzeFrame();
      frameTimes.push(now); frameTimes = frameTimes.filter((t) => now - t < 2000);
      stopBtn.title = `${(frameTimes.length / 2).toFixed(1)} analiz/sn`;
    }
    if (now - lastSample >= SAMPLE_MS) { lastSample = now; pushSample(); }
    $("elapsed").textContent = fmtTime(elapsedSec());
  } finally { busy = false; }
}

let lastRafT = 0;
function loop(now) {
  if (!running) return;
  lastRafT = performance.now();
  tick(now);
  requestAnimationFrame(loop);
}

const bgTimer = new Worker(URL.createObjectURL(new Blob(
  ["setInterval(() => postMessage(0), 200);"], { type: "text/javascript" })));
bgTimer.onmessage = () => {
  // Sekme gizliyse ya da pencere başka bir uygulamanın altında kaldığı için rAF durduysa
  if (running && (document.hidden || performance.now() - lastRafT > 400)) tick(performance.now());
};

const work = document.createElement("canvas");
const wctx = work.getContext("2d", { willReadFrequently: true });
const face48 = document.createElement("canvas"); face48.width = face48.height = 48;
const fctx = face48.getContext("2d", { willReadFrequently: true });

function detectFaces() {
  const W = video.videoWidth, H = video.videoHeight;
  work.width = W; work.height = H;
  wctx.drawImage(video, 0, 0, W, H);
  let boxes = runDetector(work, 0, 0, 1);
  // Online ders galerisi: yüzler küçük olduğu için kareyi parçalara bölüp ayrıca tara
  if (mode === "screen" || (mode === "file" && W >= 1200)) {
    for (const n of [2, 3]) {
      const tw = W / n, th = H / n;
      const tile = document.createElement("canvas");
      tile.width = Math.round(tw); tile.height = Math.round(th);
      const tc = tile.getContext("2d");
      for (let gy = 0; gy < n; gy++) for (let gx = 0; gx < n; gx++) {
        tc.drawImage(work, gx * tw, gy * th, tw, th, 0, 0, tile.width, tile.height);
        boxes = boxes.concat(runDetector(tile, gx * tw, gy * th, tw / tile.width));
      }
    }
    boxes = nms(boxes, 0.3);
  }
  return boxes;
}

function runDetector(canvas, ox, oy, s) {
  const res = detector.detect(canvas);
  return res.detections.map((d) => {
    const b = d.boundingBox;
    const kp = (d.keypoints || []).map((k) => ({ x: ox + k.x * canvas.width * s, y: oy + k.y * canvas.height * s }));
    return { x: ox + b.originX * s, y: oy + b.originY * s, w: b.width * s, h: b.height * s, score: d.categories[0].score, kp };
  });
}

function nms(boxes, thr) {
  boxes.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of boxes) {
    if (keep.every((k) => iou(k, b) < thr && !contains(k, b))) keep.push(b);
  }
  return keep;
}
function iou(a, b) {
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (a.w * a.h + b.w * b.h - inter);
}
function contains(a, b) {
  const cx = b.x + b.w / 2, cy = b.y + b.h / 2;
  return cx > a.x && cx < a.x + a.w && cy > a.y && cy < a.y + a.h;
}

// Baş yönü: burun ucunun gözlerin ortasına göre kayması (yaw) ve dikey konumu (pitch)
function frontalness(kp) {
  if (!kp || kp.length < 3) return 1;
  const [rEye, lEye, nose] = kp;
  const ex = (rEye.x + lEye.x) / 2, ey = (rEye.y + lEye.y) / 2;
  const d = Math.hypot(rEye.x - lEye.x, rEye.y - lEye.y) || 1;
  const yaw = (nose.x - ex) / d;              // ~0 karşıya bakarken
  const pitch = (nose.y - ey) / d;            // ~0.55 karşıya bakarken
  const fy = clamp(1 - Math.max(0, Math.abs(yaw) - 0.12) / 0.45, 0, 1);
  const fp = clamp(1 - Math.max(0, Math.abs(pitch - 0.55) - 0.15) / 0.4, 0, 1);
  return fy * fp;
}

async function classify(boxes) {
  const n = boxes.length;
  const data = new Float32Array(n * 48 * 48);
  boxes.forEach((b, i) => {
    // FER2013 kırpımlarına benzesin diye kutuyu biraz genişletip kare yap
    const side = Math.max(b.w, b.h) * 1.15;
    const cx = b.x + b.w / 2, cy = b.y + b.h / 2 - b.h * 0.05;
    fctx.drawImage(work, cx - side / 2, cy - side / 2, side, side, 0, 0, 48, 48);
    const px = fctx.getImageData(0, 0, 48, 48).data;
    for (let j = 0; j < 48 * 48; j++) {
      data[i * 2304 + j] = (0.299 * px[j * 4] + 0.587 * px[j * 4 + 1] + 0.114 * px[j * 4 + 2]) / 255;
    }
  });
  const out = await session.run({ image: new ort.Tensor("float32", data, [n, 1, 48, 48]) });
  const p = out.probs.data;
  return boxes.map((_, i) => Array.from(p.slice(i * 7, i * 7 + 7)));
}

function scoreFace(p, front) {
  // İlgi: ekrana dönüklük × ifade katsayısı
  const expr = clamp(0.7 + 0.35 * (p[HAP] + p[SUR]) - 0.45 * p[SAD] - 0.15 * p[DIS], 0, 1);
  const interest = front * expr;
  // Kafa karışıklığı: kaş çatma / gerginlik ile ilişkili sınıfların ağırlıklı toplamı
  const raw = 0.65 * p[ANG] + 0.55 * p[FEA] + 0.45 * p[SUR] + 0.4 * p[SAD] + 0.5 * p[DIS] - 0.35 * p[HAP];
  const confusion = clamp(raw * 1.6, 0, 1);
  return { interest, confusion };
}

function detectPhones() {
  if (!phoneDetector) return [];
  // Her iki analizden birinde çalıştır: telefon dedektörü yüz dedektöründen ağır
  if (frameNo++ % 2 === 0) {
    lastPhones = phoneDetector.detect(work).detections.map((d) => {
      const b = d.boundingBox;
      return { x: b.originX, y: b.originY, w: b.width, h: b.height, score: d.categories[0].score };
    });
  }
  return lastPhones;
}

// Baş yönü bileşenleri: yaw (sağa/sola), pitch (aşağı/yukarı)
function headPose(kp) {
  if (!kp || kp.length < 3) return { yaw: 0, pitch: 0.55 };
  const [rEye, lEye, nose] = kp;
  const ex = (rEye.x + lEye.x) / 2, ey = (rEye.y + lEye.y) / 2;
  const d = Math.hypot(rEye.x - lEye.x, rEye.y - lEye.y) || 1;
  return { yaw: (nose.x - ex) / d, pitch: (nose.y - ey) / d };
}

// ---------- Anonim kişi takibi ----------
// Yüzler kimlik tanınmadan, yalnızca konumlarına göre kareden kareye eşleştirilir.
// Her yeni kişiye oturum içinde geçerli bir numara verilir (Öğrenci 1, 2, ...).
// Görüntü ya da yüz özelliği saklanmaz; oturum bitince numaralar sıfırlanır.
let tracks = [];        // {id, cx, cy, w, lastSeen, streak, stats}
let nextId = 1;
let lastAnalysisT = 0;
const TRACK_TTL = 4;    // sn: bu süre görünmeyen kişinin izi kapanır
const PHONE_STREAK = 3; // ~0.5 sn kesintisiz telefon kullanımı

function assignTracks(faces, t) {
  const alive = tracks.filter((tr) => t - tr.lastSeen <= TRACK_TTL);
  // Tüm aday çiftlerini mesafeye göre sırala, açgözlü eşleştir
  const pairs = [];
  faces.forEach((f, i) => {
    const cx = f.x + f.w / 2, cy = f.y + f.h / 2;
    alive.forEach((tr, j) => {
      const d = Math.hypot(tr.cx - cx, tr.cy - cy) / Math.max(f.w, tr.w);
      const sizeRatio = Math.max(f.w, tr.w) / Math.min(f.w, tr.w);
      if (d < 1.0 && sizeRatio < 1.6) pairs.push({ i, j, d });
    });
  });
  pairs.sort((a, b) => a.d - b.d);
  const faceTrack = new Array(faces.length).fill(null);
  const used = new Set();
  for (const p of pairs) {
    if (faceTrack[p.i] || used.has(p.j)) continue;
    faceTrack[p.i] = alive[p.j];
    used.add(p.j);
  }
  faces.forEach((f, i) => {
    let tr = faceTrack[i];
    if (!tr) {
      tr = { id: nextId++, streak: 0, firstSeen: t,
             stats: { seen: 0, interest: 0, confusion: 0, phone: 0, looking: 0, emo: new Array(7).fill(0) } };
      tracks.push(tr);
      faceTrack[i] = tr;
    }
    tr.cx = f.x + f.w / 2; tr.cy = f.y + f.h / 2; tr.w = f.w; tr.lastSeen = t;
  });
  return faceTrack;
}

// Telefon kullanımı = telefon kişinin elinde/önünde VE kişi ekrana değil telefona bakıyor.
// Telefon yakında olsa bile kişi ekrana dönükse sayılmaz.
function usingPhone(f, phones) {
  const fx = f.x + f.w / 2, fy = f.y + f.h / 2;
  const pose = headPose(f.kp);
  const front = frontalness(f.kp);
  return phones.some((p) => {
    const px = p.x + p.w / 2, py = p.y + p.h / 2;
    const dx = (px - fx) / f.w, dy = (py - fy) / f.h;
    if (Math.abs(dx) > 1.6 || dy < -0.6 || dy > 3.2) return false;   // yakınlık
    const raised = dy < 1.1 && Math.abs(dx) < 1.0;                    // yüz hizasına kaldırılmış
    const lookingDown = pose.pitch > 0.78;                             // baş aşağı eğik
    const turnedToPhone = Math.abs(pose.yaw) > 0.2 && Math.sign(pose.yaw) === Math.sign(dx);
    return raised || lookingDown || turnedToPhone || front < 0.45;
  });
}

async function analyzeFrame() {
  const t = elapsedSec();
  const dt = lastAnalysisT ? Math.min(1, t - lastAnalysisT) : 0;
  lastAnalysisT = t;
  const boxes = detectFaces();
  const phones = detectPhones();
  syncOverlay();
  octx.clearRect(0, 0, overlay.width, overlay.height);
  phones.forEach(drawPhone);
  const faceTrack = assignTracks(boxes, t);
  // Kısa süreli yanlış tespitleri ele: artarken hızlı, düşerken yavaş
  const owner = boxes.map((b, i) => {
    const tr = faceTrack[i];
    tr.streak = usingPhone(b, phones) ? Math.min(tr.streak + 1, 6) : Math.max(0, tr.streak - 2);
    return tr.streak >= PHONE_STREAK;
  });
  const phoneUsers = owner.filter(Boolean).length;
  $("faceCount").textContent = boxes.length;
  maxFaces = Math.max(maxFaces, boxes.length);
  $("phoneCount").textContent = phoneUsers;
  acc.phone.push(phoneUsers);
  if (!boxes.length) {
    acc.interest.push(0); acc.faces.push(0); acc.looking.push(0);
    $("lookingCount").textContent = 0;
    updateMeters();
    return;
  }
  const probs = await classify(boxes);
  let si = 0, sc = 0, looking = 0;
  const mean = new Array(7).fill(0);
  boxes.forEach((b, i) => {
    const front = frontalness(b.kp);
    const s = scoreFace(probs[i], front);
    if (owner[i]) s.interest *= 0.15;   // telefonla ilgilenen kişi derse odaklı sayılmaz
    si += s.interest; sc += s.confusion;
    const isLooking = front > 0.5 && !owner[i];
    if (isLooking) looking++;
    probs[i].forEach((v, k) => (mean[k] += v / boxes.length));
    // Kişi bazlı birikimler (süre ağırlıklı)
    const st = faceTrack[i].stats;
    st.seen += dt; st.interest += s.interest * dt; st.confusion += s.confusion * dt;
    if (owner[i]) st.phone += dt;
    if (isLooking) st.looking += dt;
    probs[i].forEach((v, k) => { st.emo[k] += v * dt; sessionEmo[k] += v * dt; });
    lookTotal += dt; if (isLooking) lookSum += dt;
    drawBox(b, probs[i], s, owner[i], faceTrack[i].id);
  });
  acc.interest.push(si / boxes.length);
  acc.confusion.push(sc / boxes.length);
  acc.faces.push(boxes.length);
  acc.looking.push(looking);
  $("lookingCount").textContent = looking;
  smooth.probs = smooth.probs ? smooth.probs.map((v, k) => 0.8 * v + 0.2 * mean[k]) : mean;
  updateMeters();
}

function syncOverlay() {
  const r = overlay.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (overlay.width !== Math.round(r.width * dpr)) { overlay.width = Math.round(r.width * dpr); overlay.height = Math.round(r.height * dpr); }
}

function toOverlay(b) {
  const W = video.videoWidth, H = video.videoHeight;
  const sc = Math.min(overlay.width / W, overlay.height / H);
  const ox = (overlay.width - W * sc) / 2, oy = (overlay.height - H * sc) / 2;
  return { x: ox + b.x * sc, y: oy + b.y * sc, w: b.w * sc, h: b.h * sc };
}

function drawPhone(p) {
  const { x, y, w, h } = toOverlay(p);
  octx.save();
  octx.setLineDash([8, 6]);
  octx.lineWidth = Math.max(2, overlay.width / 500);
  octx.strokeStyle = COLORS.red;
  octx.strokeRect(x, y, w, h);
  octx.restore();
  const fs = Math.max(12, Math.min(20, w / 4));
  octx.font = `700 ${fs}px "Atkinson Hyperlegible", sans-serif`;
  octx.fillStyle = COLORS.red;
  octx.fillText("Telefon", x, y + h + fs + 2);
}

function drawBox(b, p, s, phone, id) {
  // video object-fit: contain dönüşümü
  const W = video.videoWidth, H = video.videoHeight;
  const sc = Math.min(overlay.width / W, overlay.height / H);
  const ox = (overlay.width - W * sc) / 2, oy = (overlay.height - H * sc) / 2;
  const x = ox + b.x * sc, y = oy + b.y * sc, w = b.w * sc, h = b.h * sc;
  const confused = s.confusion > 0.45 || phone;
  octx.lineWidth = Math.max(1.5, overlay.width / 600);
  octx.strokeStyle = confused ? COLORS.red : "rgba(255,255,255,.9)";
  octx.strokeRect(x, y, w, h);
  const top = p.indexOf(Math.max(...p));
  const fs = Math.max(12, Math.min(22, w / 5));
  octx.font = `700 ${fs}px "Atkinson Hyperlegible", sans-serif`;
  const label = `Öğrenci ${id} · ` + (phone ? "Telefonda" : `${EMO[top]} ${Math.round(p[top] * 100)}%`);
  const tw = octx.measureText(label).width + 10;
  octx.fillStyle = confused ? COLORS.red : COLORS.ink;
  octx.fillRect(x, y - fs - 8, tw, fs + 8);
  octx.fillStyle = "#fff";
  octx.fillText(label, x + 5, y - 6);
}

function updateMeters() {
  const lastI = acc.interest.at(-1) ?? 0;
  const lastC = acc.confusion.at(-1);
  smooth.interest = smooth.interest == null ? lastI : 0.85 * smooth.interest + 0.15 * lastI;
  if (lastC != null) smooth.confusion = smooth.confusion == null ? lastC : 0.85 * smooth.confusion + 0.15 * lastC;
  const iv = Math.round(smooth.interest * 100), cv = Math.round((smooth.confusion ?? 0) * 100);
  $("interestVal").textContent = iv; $("interestBar").style.width = iv + "%";
  $("confusionVal").textContent = smooth.confusion == null ? "–" : cv; $("confusionBar").style.width = cv + "%";
  if (smooth.probs) smooth.probs.forEach((v, k) => {
    $("eb" + k).style.width = (v * 100).toFixed(0) + "%";
    $("ev" + k).textContent = Math.round(v * 100);
  });
  pushMini(iv, smooth.confusion == null ? null : cv);
}

// ---------- Köşede kayan mini gösterge ----------
function pushMini(iv, cv) {
  if (!miniOpen()) return;
  const t = elapsedSec();
  const recent = notes.filter((n) => t - n.t < 12).at(-1);
  updateMini({
    interest: iv, confusion: cv,
    faces: $("faceCount").textContent, looking: $("lookingCount").textContent, phones: $("phoneCount").textContent,
    elapsed: fmtTime(t),
    history: samples.map((s, i) => ({ interest: smoothAt(i, "interest"), confusion: smoothAt(i, "confusion") })),
    note: recent ? { text: recent.text, kind: recent.kind } : null,
  });
}

function setMiniBtn() { $("miniBtn").textContent = miniOpen() ? "Mini göstergeyi kapat" : "Mini gösterge"; }

$("miniBtn").addEventListener("click", async () => {
  if (miniOpen()) { closeMini(); setMiniBtn(); return; }
  try {
    await openMini(setMiniBtn);
    setMiniBtn();
    pushMini(Math.round((smooth.interest ?? 0) * 100), smooth.confusion == null ? null : Math.round(smooth.confusion * 100));
  } catch (e) {
    console.warn(e);
    alert("Mini gösterge açılamadı. Chrome veya Edge'in güncel sürümünü kullanın.");
  }
});

// ---------- Zaman çizelgesi ----------
function pushSample() {
  if (!acc.interest.length) return;
  const avg = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
  const t = elapsedSec();
  const s = {
    t, topic: currentTopic,
    interest: avg(acc.interest) * 100,
    confusion: acc.confusion.length ? avg(acc.confusion) * 100 : (samples.at(-1)?.confusion ?? 0),
    faces: Math.round(avg(acc.faces)),
    looking: Math.round(avg(acc.looking)),
    phones: acc.phone.length ? Math.round(avg(acc.phone)) : 0,
  };
  samples.push(s);
  acc = { interest: [], confusion: [], faces: [], looking: [], phone: [] };
  detectMoments(t);
  drawTimeline();
}

function windowAvg(key, secs) {
  const t = samples.at(-1).t;
  const w = samples.filter((s) => t - s.t <= secs);
  return w.reduce((x, s) => x + s[key], 0) / w.length;
}

function detectMoments(t) {
  const last3 = samples.slice(-3);
  if (last3.length === 3 && last3.every((s) => s.phones > 0) && t - lastNoteT.phone > 30) {
    notes.push({ t, kind: "phone", text: "telefona bakıldı", topic: currentTopic });
    lastNoteT.phone = t;
  }
  if (samples.length < 8) return;
  const c = windowAvg("confusion", 6), c20 = windowAvg("confusion", 30);
  if (c > 38 && c > c20 * 1.25 && t - lastNoteT.confusion > 30) {
    notes.push({ t, kind: "confusion", text: "burada kafalar karıştı", topic: currentTopic });
    lastNoteT.confusion = t;
  }
  const i = windowAvg("interest", 10);
  if (i < 35 && t - lastNoteT.interest > 45) {
    notes.push({ t, kind: "interest", text: "ilgi düştü", topic: currentTopic });
    lastNoteT.interest = t;
  }
}

function drawTimeline(forceW) {
  const dpr = forceW ? 2 : (window.devicePixelRatio || 1);
  const cssW = forceW || tl.clientWidth || 800, cssH = 260;
  tl.width = cssW * dpr; tl.height = cssH * dpr;
  if (!forceW) tl.style.height = cssH + "px";
  const c = tctx;
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, cssW, cssH);
  const L = 54, R = 16, T = 40, B = 28;
  const w = cssW - L - R, h = cssH - T - B;
  // defter kareleri
  c.strokeStyle = COLORS.grid; c.lineWidth = 1;
  for (let x = L; x <= cssW; x += 16) { c.beginPath(); c.moveTo(x + .5, 0); c.lineTo(x + .5, cssH); c.stroke(); }
  for (let y = 0; y <= cssH; y += 16) { c.beginPath(); c.moveTo(0, y + .5); c.lineTo(cssW, y + .5); c.stroke(); }
  // kenar çizgisi
  c.strokeStyle = COLORS.margin; c.lineWidth = 1.5;
  c.beginPath(); c.moveTo(L - 8, 0); c.lineTo(L - 8, cssH); c.stroke();
  // eksen etiketleri
  c.fillStyle = COLORS.soft; c.font = "12px 'Atkinson Hyperlegible', sans-serif"; c.textAlign = "right";
  for (const v of [0, 50, 100]) c.fillText(v, L - 14, T + h - (v / 100) * h + 4);

  const span = Math.max(120, samples.at(-1)?.t ?? 0);
  const X = (t) => L + (t / span) * w;
  const Y = (v) => T + h - (clamp(v, 0, 100) / 100) * h;

  c.textAlign = "center";
  const step = niceStep(span);
  for (let t = 0; t <= span; t += step) c.fillText(fmtTime(t), X(t), cssH - 8);

  // konu bantları
  topics.forEach((tp, i) => {
    const x = X(tp.start);
    c.strokeStyle = COLORS.graphite; c.setLineDash([4, 4]); c.lineWidth = 1;
    c.beginPath(); c.moveTo(x, T - 6); c.lineTo(x, T + h); c.stroke(); c.setLineDash([]);
    c.fillStyle = COLORS.graphite; c.textAlign = "left";
    c.font = "600 20px Caveat, cursive";
    const next = topics[i + 1] ? X(topics[i + 1].start) : L + w;
    c.save(); c.beginPath(); c.rect(x, 0, next - x, T); c.clip();
    c.fillText(tp.name, x + 6, T - 14); c.restore();
  });

  if (samples.length < 2) {
    c.fillStyle = COLORS.soft; c.textAlign = "center"; c.font = "22px Caveat, cursive";
    c.fillText("Oturum başlayınca dersin akışı buraya çizilecek", L + w / 2, T + h / 2);
    return;
  }

  const line = (key, color, width) => {
    c.strokeStyle = color; c.lineWidth = width; c.lineJoin = "round"; c.lineCap = "round";
    c.beginPath();
    samples.forEach((s, i) => {
      const v = smoothAt(i, key);
      i ? c.lineTo(X(s.t), Y(v)) : c.moveTo(X(s.t), Y(v));
    });
    c.stroke();
  };
  line("interest", COLORS.ink, 2.4);
  line("confusion", COLORS.red, 2.4);

  // kırmızı kalem notları
  notes.forEach((n) => {
    const i = samples.findIndex((s) => s.t >= n.t - 0.01);
    const v = smoothAt(i < 0 ? samples.length - 1 : i, n.kind === "phone" ? "interest" : n.kind);
    const x = X(n.t), y = Y(v);
    const col = n.kind === "interest" ? COLORS.ink : COLORS.red;
    c.strokeStyle = col; c.lineWidth = 1.8;
    c.beginPath(); c.ellipse(x, y, 13, 9, -0.2, 0.2, Math.PI * 2.05); c.stroke();
    c.fillStyle = col; c.font = "700 19px Caveat, cursive";
    const below = y < T + 34;
    c.textAlign = x > L + w - 120 ? "right" : "left";
    c.fillText(n.text, x + (c.textAlign === "left" ? 14 : -14), below ? y + 28 : y - 14);
  });
}

function smoothAt(i, key) {
  let s = 0, n = 0;
  for (let j = Math.max(0, i - 2); j <= Math.min(samples.length - 1, i + 2); j++) { s += samples[j][key]; n++; }
  return s / n;
}
function niceStep(span) {
  for (const s of [15, 30, 60, 120, 300, 600, 900, 1800]) if (span / s <= 8) return s;
  return 3600;
}
window.addEventListener("resize", drawTimeline);

// ---------- Rapor ----------
function topicStats() {
  const end = samples.at(-1).t;
  return topics.map((tp, i) => {
    const stop = topics[i + 1]?.start ?? end + 1;
    const ss = samples.filter((s) => s.t >= tp.start && s.t < stop);
    if (!ss.length) return null;
    const avg = (k) => ss.reduce((x, s) => x + s[k], 0) / ss.length;
    const peak = ss.reduce((m, s) => (s.confusion > m.confusion ? s : m), ss[0]);
    const phoneSec = ss.filter((s) => s.phones > 0).length;
    return { phoneSec, start: tp.start, name: tp.name, dur: stop - tp.start > end ? end - tp.start : Math.min(stop, end) - tp.start, interest: avg("interest"), confusion: avg("confusion"), peak };
  }).filter(Boolean);
}

function buildReport() {
  const st = topicStats();
  const worst = st.reduce((m, s) => (s.confusion > m.confusion ? s : m), st[0]);
  const lowest = st.reduce((m, s) => (s.interest < m.interest ? s : m), st[0]);
  const meanI = samples.reduce((x, s) => x + s.interest, 0) / samples.length;
  let text;
  const sawFaces = samples.some((s) => s.faces > 0);
  if (!sawFaces) {
    text = "Bu oturumda hiç yüz algılanmadı. Kameranın yüzleri net ve önden gördüğünden emin olun.";
  } else if (worst.confusion < 15) {
    text = `Belirgin bir kafa karışıklığı görülmedi. Ortalama ilgi ${Math.round(meanI)}` +
      (st.length > 1 ? `, ilginin en düşük olduğu konu “${lowest.name}”.` : ".");
  } else if (st.length > 1) {
    text = `En çok “${worst.name}” konusunda kafalar karıştı (ort. ${Math.round(worst.confusion)}). ` +
      (lowest.name !== worst.name ? `İlginin en düşük olduğu konu “${lowest.name}”. ` : "") +
      `Bir sonraki derste bu kısmı bir örnekle tekrar etmek iyi olabilir.`;
  } else {
    text = `Ortalama ilgi ${Math.round(meanI)}, ortalama kafa karışıklığı ${Math.round(worst.confusion)}. ` +
      `Karışıklığın zirve yaptığı an ${fmtTime(worst.peak.t)}. Konuları işaretlerseniz rapor konu bazında karşılaştırma yapar.`;
  }
  const phoneTotal = st.reduce((x, s) => x + s.phoneSec, 0);
  if (phoneTotal >= 3) {
    const ph = st.reduce((m, s) => (s.phoneSec > m.phoneSec ? s : m), st[0]);
    text += ` Toplam ${fmtTime(phoneTotal)} boyunca telefonla ilgilenildi` + (st.length > 1 ? `, en çok “${ph.name}” sırasında.` : ".");
  }
  lastSummary = text;
  $("reportSummary").textContent = text;
  $("topicTable").innerHTML = st.map((s) => `
    <tr class="${st.length > 1 && s === worst ? "worst" : ""}">
      <td>${escapeHtml(s.name)}</td><td>${fmtTime(s.dur)}</td>
      <td>${Math.round(s.interest)}</td><td>${Math.round(s.confusion)}</td>
      <td>${Math.round(s.peak.confusion)} <small>(${fmtTime(s.peak.t)})</small></td>
      <td>${s.phoneSec ? fmtTime(s.phoneSec) : "–"}</td>
    </tr>`).join("");
  const ppl = peopleStats();
  $("peopleTable").innerHTML = ppl.length ? ppl.map((p) => `
    <tr><td>Öğrenci ${p.id}</td><td>${fmtTime(p.seen)}</td><td>${Math.round(p.interest)}</td>
    <td>${Math.round(p.confusion)}</td><td>%${Math.round(p.looking)}</td><td>${p.phone >= 1 ? fmtTime(p.phone) : "–"}</td></tr>`).join("")
    : `<tr><td colspan="6">En az 5 saniye görülen kişi yok.</td></tr>`;
  $("report").hidden = false;
  $("report").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

// Kişi bazlı özet: 5 saniyeden kısa görünen izler (yanlış tespit, geçen biri) elenir
function peopleStats() {
  return tracks.filter((tr) => tr.stats.seen >= 5).map((tr) => ({
    id: tr.id,
    seen: tr.stats.seen,
    interest: (tr.stats.interest / tr.stats.seen) * 100,
    confusion: (tr.stats.confusion / tr.stats.seen) * 100,
    looking: (tr.stats.looking / tr.stats.seen) * 100,
    phone: tr.stats.phone,
    topEmo: EMO[tr.stats.emo.indexOf(Math.max(...tr.stats.emo))],
  }));
}

$("peopleBtn").addEventListener("click", () => {
  const wrap = $("peopleWrap"), btn = $("peopleBtn");
  wrap.hidden = !wrap.hidden;
  btn.setAttribute("aria-expanded", String(!wrap.hidden));
  btn.textContent = wrap.hidden ? "Tabloyu göster" : "Tabloyu gizle";
});

function reportData() {
  const st = topicStats();
  const mean = (k) => samples.reduce((x, s) => x + s[k], 0) / samples.length;
  const phoneTotal = st.reduce((x, s) => x + s.phoneSec, 0);
  const ph = st.reduce((m, s) => (s.phoneSec > m.phoneSec ? s : m), st[0]);
  // Zaman çizelgesini rapor için yüksek çözünürlükte çiz
  drawTimeline(1600);
  const img = tl.toDataURL("image/png");
  drawTimeline();
  const ppl = peopleStats();
  return {
    dateStr: sessionDate.toLocaleDateString("tr-TR", { day: "numeric", month: "long", year: "numeric" }),
    timeStr: sessionDate.toLocaleTimeString("tr-TR", { hour: "2-digit", minute: "2-digit" }),
    duration: samples.at(-1).t, mode, summary: lastSummary,
    meanInterest: mean("interest"), meanConfusion: mean("confusion"),
    lookingRatio: lookTotal ? (lookSum / lookTotal) * 100 : 0,
    phoneTotal, phoneTopic: ph ? ph.name : "", maxFaces,
    peopleCount: ppl.length, sawFaces: samples.some((s) => s.faces > 0),
    topics: st, notes, samples, emo: sessionEmo, timelineImg: img,
    people: $("peopleWrap").hidden ? null : ppl,   // kişi tablosu yalnızca açıkken rapora girer
    accuracy: modelAcc,
  };
}

function reportFileName(ext) {
  const d = sessionDate;
  const p = (n) => String(n).padStart(2, "0");
  return `DersNabzi rapor ${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}.${p(d.getMinutes())}.${ext}`;
}

$("pdfBtn").addEventListener("click", () => {
  const html = buildReportHTML(reportData());
  const w = window.open("", "_blank");
  if (!w) { alert("Rapor penceresi açılamadı. Tarayıcının açılır pencere engelini bu site için kapatıp tekrar deneyin."); return; }
  w.document.open();
  w.document.write(html.replace("</body>", `<script>document.title=${JSON.stringify(reportFileName("pdf").replace(/\.pdf$/, ""))};document.fonts.ready.then(()=>setTimeout(()=>print(),300));<\/script></body>`));
  w.document.close();
});

$("csvBtn").addEventListener("click", () => {
  const rows = [["saniye", "konu", "ilgi", "kafa_karisikligi", "yuz_sayisi", "ekrana_bakan", "telefonda"]]
    .concat(samples.map((s) => [s.t.toFixed(1), `"${s.topic.replace(/"/g, '""')}"`, s.interest.toFixed(1), s.confusion.toFixed(1), s.faces, s.looking, s.phones]));
  download("dersnabzi_oturum.csv", "﻿" + rows.map((r) => r.join(",")).join("\n"), "text/csv");
});
$("jsonBtn").addEventListener("click", () => {
  download("dersnabzi_oturum.json", JSON.stringify({ topics: topicStats(), people: peopleStats(), notes, samples }, null, 1), "application/json");
});
function download(name, content, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([content], { type }));
  a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ---------- Model metrikleri ----------
async function loadMetrics() {
  try {
    const m = await fetch("model/metrics.json?v=11").then((r) => r.json());
    modelAcc = m.test_accuracy;
    $("metricsBox").innerHTML = `
      <div><dt>Doğruluk</dt><dd>${(m.test_accuracy * 100).toFixed(1)}%</dd></div>
      <div><dt>Makro F1</dt><dd>${(m.test_macro_f1 * 100).toFixed(1)}</dd></div>
      <div><dt>Parametre</dt><dd>${(m.params / 1e6).toFixed(2)}M</dd></div>`;
    drawConfusion(m.confusion_matrix);
  } catch { /* metrikler henüz yok */ }
}

function drawConfusion(cm) {
  const cv = $("cmCanvas"), c = cv.getContext("2d");
  const n = cm.length, pad = 70, cell = (cv.width - pad - 6) / n;
  c.clearRect(0, 0, cv.width, cv.height);
  c.font = "12px 'Atkinson Hyperlegible', sans-serif";
  cm.forEach((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0) || 1;
    row.forEach((v, j) => {
      const r = v / tot;
      c.fillStyle = i === j ? `rgba(31,59,140,${0.08 + r * 0.92})` : `rgba(194,54,43,${r * 1.6})`;
      c.fillRect(pad + j * cell, pad + i * cell, cell - 2, cell - 2);
      c.fillStyle = r > 0.5 ? "#fff" : COLORS.graphite;
      c.textAlign = "center";
      c.fillText(Math.round(r * 100), pad + j * cell + cell / 2 - 1, pad + i * cell + cell / 2 + 4);
    });
    c.textAlign = "right"; c.fillStyle = COLORS.graphite;
    c.fillText(EMO[i], pad - 6, pad + i * cell + cell / 2 + 4);
    c.save(); c.translate(pad + i * cell + cell / 2 + 4, pad - 6); c.rotate(-Math.PI / 3);
    c.textAlign = "left"; c.fillText(EMO[i], 0, 0); c.restore();
  });
}

// ---------- Yardımcılar ----------
function clamp(v, a, b) { return Math.min(b, Math.max(a, v)); }
function fmtTime(s) { s = Math.max(0, Math.round(s)); return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`; }
function escapeHtml(s) { return s.replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]); }

init();
