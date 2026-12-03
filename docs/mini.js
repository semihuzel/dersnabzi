// DersNabzı — köşede kayan mini gösterge (her uygulamanın üstünde durur)
// Chrome/Edge: Document Picture-in-Picture. Diğerleri: canvas → video resim içinde resim.

const C = { paper: "#FBFBF8", grid: "#DCE4EE", graphite: "#2F343A", soft: "#6A727C", ink: "#1F3B8C", red: "#C2362B" };
let pipWin = null;          // Document PiP penceresi
let pipVideo = null;        // yedek yöntem: video PiP
let pipCanvas = null, pipCtx = null;
let last = null;
let onCloseCb = () => {};

export const miniSupported = () =>
  "documentPictureInPicture" in window || (document.pictureInPictureEnabled && "captureStream" in HTMLCanvasElement.prototype);

export const miniOpen = () => !!pipWin || (!!pipVideo && document.pictureInPictureElement === pipVideo);

export async function openMini(onClose) {
  onCloseCb = onClose || (() => {});
  if ("documentPictureInPicture" in window) {
    pipWin = await window.documentPictureInPicture.requestWindow({ width: 320, height: 210 });
    buildDoc(pipWin.document);
    pipWin.addEventListener("pagehide", () => { pipWin = null; onCloseCb(); });
  } else {
    pipCanvas = document.createElement("canvas");
    pipCanvas.width = 640; pipCanvas.height = 400;
    pipCtx = pipCanvas.getContext("2d");
    drawCanvas();
    pipVideo = document.createElement("video");
    pipVideo.muted = true; pipVideo.playsInline = true;
    pipVideo.srcObject = pipCanvas.captureStream(4);
    await pipVideo.play();
    await pipVideo.requestPictureInPicture();
    pipVideo.addEventListener("leavepictureinpicture", () => { pipVideo = null; onCloseCb(); }, { once: true });
  }
  if (last) updateMini(last);
}

export function closeMini() {
  if (pipWin) { pipWin.close(); pipWin = null; }
  if (pipVideo && document.pictureInPictureElement) document.exitPictureInPicture();
}

function buildDoc(doc) {
  doc.title = "DersNabzı";
  const link = doc.createElement("link");
  link.rel = "stylesheet";
  link.href = "https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Caveat:wght@700&family=Bricolage+Grotesque:opsz,wght@12..96,800&display=swap";
  doc.head.appendChild(link);
  const st = doc.createElement("style");
  st.textContent = `
    * { box-sizing: border-box; }
    body { margin: 0; padding: 12px 14px; background: ${C.paper}; color: ${C.graphite};
      font: 13px/1.35 "Atkinson Hyperlegible", system-ui, sans-serif; overflow: hidden; }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    .m span { display: block; font-weight: 700; font-size: 12px; }
    .m b { display: block; font-family: "Bricolage Grotesque", system-ui, sans-serif; font-weight: 800; font-size: 40px; line-height: 1; }
    .m.i b { color: ${C.ink}; } .m.c b { color: ${C.red}; }
    .bar { height: 5px; background: ${C.grid}; border-radius: 9px; overflow: hidden; margin-top: 4px; }
    .bar i { display: block; height: 100%; transition: width .4s; }
    .m.i .bar i { background: ${C.ink}; } .m.c .bar i { background: ${C.red}; }
    canvas { width: 100%; height: 44px; display: block; margin-top: 8px; }
    .facts { display: flex; justify-content: space-between; color: ${C.soft}; font-size: 12px; margin-top: 4px; }
    .facts b { color: ${C.graphite}; }
    .note { font-family: Caveat, cursive; font-weight: 700; font-size: 18px; color: ${C.red}; min-height: 20px; margin-top: 2px; }
    .note.blue { color: ${C.ink}; }
  `;
  doc.head.appendChild(st);
  doc.body.innerHTML = `
    <div class="row">
      <div class="m i"><span>İlgi</span><b id="i">–</b><div class="bar"><i id="ib" style="width:0"></i></div></div>
      <div class="m c"><span>Kafa karışıklığı</span><b id="c">–</b><div class="bar"><i id="cb" style="width:0"></i></div></div>
    </div>
    <canvas id="spark" width="600" height="88" aria-label="Son iki dakika"></canvas>
    <div class="facts"><span>Yüz <b id="f">0</b></span><span>Ekrana bakan <b id="l">0</b></span><span>Telefonda <b id="p">0</b></span><span id="t">00:00</span></div>
    <div class="note" id="n"></div>`;
}

// d: { interest, confusion, faces, looking, phones, elapsed, history:[{interest, confusion}], note:{text, kind}|null }
export function updateMini(d) {
  last = d;
  if (pipWin) {
    const doc = pipWin.document, $ = (id) => doc.getElementById(id);
    if (!$("i")) return;
    $("i").textContent = d.interest == null ? "–" : d.interest;
    $("c").textContent = d.confusion == null ? "–" : d.confusion;
    $("ib").style.width = (d.interest ?? 0) + "%";
    $("cb").style.width = (d.confusion ?? 0) + "%";
    $("f").textContent = d.faces; $("l").textContent = d.looking; $("p").textContent = d.phones;
    $("t").textContent = d.elapsed;
    $("n").textContent = d.note ? d.note.text : "";
    $("n").className = "note" + (d.note && d.note.kind === "interest" ? " blue" : "");
    drawSpark($("spark").getContext("2d"), 600, 88, d.history);
  } else if (pipCtx) {
    drawCanvas();
  }
}

function drawSpark(c, w, h, hist) {
  c.clearRect(0, 0, w, h);
  c.strokeStyle = C.grid; c.lineWidth = 1;
  for (let y = 0; y <= h; y += h / 4) { c.beginPath(); c.moveTo(0, y + .5); c.lineTo(w, y + .5); c.stroke(); }
  if (!hist || hist.length < 2) return;
  const n = 120, pts = hist.slice(-n);
  const X = (i) => (i / (n - 1)) * w, Y = (v) => h - 4 - (Math.max(0, Math.min(100, v)) / 100) * (h - 8);
  for (const [key, col] of [["interest", C.ink], ["confusion", C.red]]) {
    c.strokeStyle = col; c.lineWidth = 3; c.lineJoin = "round";
    c.beginPath();
    pts.forEach((p, i) => (i ? c.lineTo(X(i + n - pts.length), Y(p[key])) : c.moveTo(X(n - pts.length), Y(p[key]))));
    c.stroke();
  }
}

// Yedek yöntem: aynı paneli canvas'a çizip video olarak gösterir
function drawCanvas() {
  const c = pipCtx, W = 640, H = 400, d = last || {};
  c.fillStyle = C.paper; c.fillRect(0, 0, W, H);
  c.fillStyle = C.graphite; c.font = "700 26px sans-serif";
  c.fillText("İlgi", 28, 50); c.fillText("Kafa karışıklığı", 340, 50);
  c.font = "800 92px sans-serif";
  c.fillStyle = C.ink; c.fillText(d.interest ?? "–", 28, 140);
  c.fillStyle = C.red; c.fillText(d.confusion ?? "–", 340, 140);
  const bar = (x, v, col) => { c.fillStyle = C.grid; c.fillRect(x, 158, 270, 10); c.fillStyle = col; c.fillRect(x, 158, 2.7 * (v ?? 0), 10); };
  bar(28, d.interest, C.ink); bar(340, d.confusion, C.red);
  c.save(); c.translate(28, 190); drawSpark(c, 584, 110, d.history); c.restore();
  c.fillStyle = C.soft; c.font = "24px sans-serif";
  c.fillText(`Yüz ${d.faces ?? 0}   Ekrana bakan ${d.looking ?? 0}   Telefonda ${d.phones ?? 0}   ${d.elapsed ?? ""}`, 28, 340);
  if (d.note) { c.fillStyle = C.red; c.font = "italic 700 28px sans-serif"; c.fillText(d.note.text, 28, 380); }
}
