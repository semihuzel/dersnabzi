// DersNabzı — indirilebilir oturum raporu (yazdırılabilir A4 HTML → PDF)

const EMO = ["Kızgın", "İğrenme", "Korku", "Mutlu", "Üzgün", "Şaşkın", "Nötr"];
const SOURCE = { camera: "Kamera", screen: "Online ders ekranı", file: "Video dosyası" };

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const fmt = (s) => { s = Math.max(0, Math.round(s)); return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`; };
const r0 = (v) => Math.round(v);
const fmtLong = (s) => { s = Math.max(0, Math.round(s)); const m = Math.floor(s / 60), x = s % 60; return m ? `${m} dk ${x} sn` : `${x} sn`; };

// Basit, açıklanabilir kurallarla öneriler
export function suggestions(d) {
  const out = [];
  const st = d.topics;
  if (!d.sawFaces) return ["Oturumda yüz algılanmadı. Kamerayı dinleyicileri önden ve iyi ışıkta görecek şekilde konumlandırın."];
  const worst = st.reduce((m, s) => (s.confusion > m.confusion ? s : m), st[0]);
  const lowest = st.reduce((m, s) => (s.interest < m.interest ? s : m), st[0]);
  if (worst.confusion >= 30) {
    out.push(st.length > 1
      ? `“${worst.name}” konusunda kafa karışıklığı en yüksek seviyedeydi (ort. ${r0(worst.confusion)}). Bu konuyu bir sonraki derste somut bir örnek ya da görselle kısaca tekrar edin.`
      : `Kafa karışıklığı ortalaması ${r0(worst.confusion)}. Zirve anı (${fmt(worst.peak.t)}) civarında anlatılan kısmı bir örnekle tekrar etmeyi düşünün.`);
  }
  const confNotes = d.notes.filter((n) => n.kind === "confusion");
  if (confNotes.length >= 2) {
    confNotes.sort((a, b) => a.t - b.t);
    out.push(`Kafa karışıklığı ${confNotes.length} kez belirgin şekilde sıçradı (${confNotes.slice(0, 4).map((n) => fmt(n.t)).join(", ")}). Bu anlarda “Buraya kadar soru var mı?” gibi kısa bir kontrol arası verin.`);
  }
  if (st.length > 1 && lowest.interest < 50 && lowest !== worst) {
    out.push(`“${lowest.name}” sırasında ilgi düştü (ort. ${r0(lowest.interest)}). Bu bölüme kısa bir soru, anket ya da uygulama ekleyerek dinleyiciyi sürece katın.`);
  }
  // İlginin ders boyunca seyri: ilk üçte bir ile son üçte bir
  const n = d.samples.length;
  if (n >= 90) {
    const avg = (a) => a.reduce((x, s) => x + s.interest, 0) / a.length;
    const first = avg(d.samples.slice(0, Math.floor(n / 3)));
    const last = avg(d.samples.slice(Math.floor((2 * n) / 3)));
    if (first - last >= 15) {
      out.push(`İlgi dersin sonuna doğru ${r0(first)} seviyesinden ${r0(last)} seviyesine indi. Uzun anlatımları 10-15 dakikalık parçalara bölüp araya kısa etkinlikler koyun.`);
    }
  }
  if (d.phoneTotal >= 20) {
    out.push(`Toplam ${fmt(d.phoneTotal)} boyunca telefonla ilgilenildi. Telefon kullanımının yoğunlaştığı konuyu (${esc(d.phoneTopic)}) daha etkileşimli hâle getirmeyi deneyin.`);
  }
  if (d.lookingRatio < 50) {
    out.push(`Yüzlerin yalnızca %${r0(d.lookingRatio)}'i çoğunlukla ekrana dönüktü. Sunum ekranının herkes tarafından rahat görülebildiğini kontrol edin.`);
  }
  if (!out.length) out.push("Ders genel olarak dengeli ilerledi: belirgin bir kopuş ya da kafa karışıklığı görülmedi. Aynı akışı koruyabilirsiniz.");
  return out;
}

function bar(v, color) {
  const w = Math.max(0, Math.min(100, v));
  return `<span class="bar"><i style="width:${w}%;background:${color}"></i></span>`;
}

export function buildReportHTML(d) {
  const st = d.topics;
  const worst = st.length > 1 ? st.reduce((m, s) => (s.confusion > m.confusion ? s : m), st[0]) : null;
  const emoTotal = d.emo.reduce((a, b) => a + b, 0) || 1;
  const emoRows = d.emo.map((v, i) => ({ name: EMO[i], p: (v / emoTotal) * 100 })).sort((a, b) => b.p - a.p);
  const sugg = suggestions(d);
  const notes = [...d.notes].sort((a, b) => a.t - b.t);
  const noteKind = { confusion: "Kafa karışıklığı sıçradı", interest: "İlgi düştü", phone: "Telefona bakıldı" };

  return `<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<title>DersNabzı Oturum Raporu ${esc(d.dateStr)}</title>
<link href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Caveat:wght@600;700&family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&display=swap" rel="stylesheet">
<style>
  @page { size: A4; margin: 14mm 14mm 16mm; }
  :root { --paper:#FBFBF8; --grid:#DCE4EE; --graphite:#2F343A; --soft:#5F6770; --ink:#1F3B8C; --red:#B8322A; --margin:#E8A5A0; }
  * { box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  body { margin: 0; background: #fff; color: var(--graphite); font: 10.5pt/1.5 "Atkinson Hyperlegible", Verdana, sans-serif; }
  .page { max-width: 190mm; margin: 0 auto; padding: 8mm 0; }
  h1, h2 { font-family: "Bricolage Grotesque", Georgia, sans-serif; margin: 0; letter-spacing: -0.01em; }
  h1 { font-size: 26pt; font-weight: 800; line-height: 1.05; }
  h2 { break-after: avoid; font-size: 14pt; font-weight: 800; margin: 18px 0 8px; padding-top: 10px; border-top: 2px solid var(--graphite); }
  .head { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; padding-bottom: 10px; border-bottom: 1.5px solid var(--margin); }
  .brand { font-family: "Bricolage Grotesque", Georgia, sans-serif; font-weight: 800; font-size: 12pt; color: var(--ink); }
  .meta { text-align: right; color: var(--soft); font-size: 9.5pt; }
  .summary { font-family: Caveat, cursive; font-size: 17pt; line-height: 1.2; color: var(--red); margin: 14px 0 6px; }
  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 10px; }
  .kpi { padding: 8px 10px; background: var(--paper); border-left: 3px solid var(--graphite); }
  .kpi b { display: block; font-family: "Bricolage Grotesque", Georgia, sans-serif; font-size: 20pt; font-weight: 800; line-height: 1.1; }
  .kpi span { font-size: 8.5pt; color: var(--soft); }
  .kpi.ink { border-color: var(--ink); } .kpi.ink b { color: var(--ink); }
  .kpi.red { border-color: var(--red); } .kpi.red b { color: var(--red); }
  .facts { display: flex; flex-wrap: wrap; gap: 4px 18px; color: var(--soft); font-size: 9pt; margin-top: 8px; }
  .chart { width: 100%; border: 1px solid var(--grid); }
  .legend { font-family: Caveat, cursive; font-size: 13pt; display: flex; gap: 16px; }
  .legend .i { color: var(--ink); } .legend .c { color: var(--red); }
  table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 9.5pt; }
  th { text-align: left; font-size: 8.5pt; color: var(--soft); padding: 5px 6px; border-bottom: 1.5px solid var(--graphite); }
  td { padding: 5px 6px; border-bottom: 1px solid var(--grid); vertical-align: middle; }
  tr.worst td { background: #F6DEDB; }
  .bar { display: inline-block; width: 52px; height: 6px; background: var(--grid); border-radius: 3px; overflow: hidden; vertical-align: middle; margin-left: 6px; }
  .bar i { display: block; height: 100%; }
  .two { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }
  .emo li { display: grid; grid-template-columns: 64px 1fr 34px; gap: 8px; align-items: center; }
  .emo .bar { width: 100%; margin: 0; }
  ul { margin: 0; padding-left: 1.1em; } ol { margin: 0; padding-left: 1.2em; }
  .emo { list-style: none; padding: 0; display: grid; gap: 3px; }
  .moments li { margin-bottom: 2px; }
  .moments .t { font-variant-numeric: tabular-nums; font-weight: 700; display: inline-block; width: 44px; }
  .sugg li { margin-bottom: 6px; }
  .small { font-size: 8.5pt; color: var(--soft); }
  .foot { margin-top: 18px; padding-top: 8px; border-top: 1px solid var(--grid); font-size: 8pt; color: var(--soft); }
  .avoid { break-inside: avoid; }
  @media screen { body { background: #EEF1F4; } .page { background: #fff; padding: 14mm; margin: 16px auto; box-shadow: 0 1px 3px rgba(0,0,0,.12); } }
</style></head>
<body><div class="page">

<div class="head">
  <div><div class="brand">DersNabzı</div><h1>Oturum raporu</h1></div>
  <div class="meta">${esc(d.dateStr)}, saat ${esc(d.timeStr)}<br>Süre: ${fmtLong(d.duration)}<br>Kaynak: ${esc(SOURCE[d.mode] || d.mode)}</div>
</div>

<p class="summary">${esc(d.summary)}</p>

<div class="kpis avoid">
  <div class="kpi ink"><b>${r0(d.meanInterest)}</b><span>Ortalama ilgi (0-100)</span></div>
  <div class="kpi red"><b>${r0(d.meanConfusion)}</b><span>Ortalama kafa karışıklığı (0-100)</span></div>
  <div class="kpi"><b>%${r0(d.lookingRatio)}</b><span>Ekrana dönük yüz oranı</span></div>
  <div class="kpi"><b>${d.phoneTotal >= 1 ? fmt(d.phoneTotal) : "–"}</b><span>Telefonla geçen süre</span></div>
</div>
<div class="facts">
  <span>En fazla aynı anda görülen yüz: <b>${d.maxFaces}</b></span>
  <span>Takip edilen kişi (5 sn+): <b>${d.peopleCount}</b></span>
  <span>İşaretlenen konu: <b>${st.length}</b></span>
  <span>Otomatik not: <b>${notes.length}</b></span>
</div>

<div class="avoid">
<h2>Dersin akışı</h2>
<div class="legend"><span class="i">— ilgi</span><span class="c">— kafa karışıklığı</span></div>
<img class="chart" src="${d.timelineImg}" alt="İlgi ve kafa karışıklığının zaman içindeki değişimi">
</div>

<div class="two">
  <div class="avoid">
    <h2>Önemli anlar</h2>
    ${notes.length ? `<ul class="moments">${notes.map((n) => `<li><span class="t">${fmt(n.t)}</span>${noteKind[n.kind] || esc(n.text)}${n.topic ? ` <span class="small">(${esc(n.topic)})</span>` : ""}</li>`).join("")}</ul>`
      : `<p class="small">Belirgin bir sıçrama ya da düşüş kaydedilmedi.</p>`}
  </div>
  <div class="avoid">
    <h2>Sınıfın yüz ifadesi</h2>
    <ul class="emo">${emoRows.map((e) => `<li><span>${e.name}</span>${bar(e.p, "#6A727C")}<span>%${r0(e.p)}</span></li>`).join("")}</ul>
    <p class="small" style="margin-top:6px">Oturum boyunca görülen tüm yüzlerin, görülme süresine göre ağırlıklı ortalaması.</p>
  </div>
</div>

<div class="avoid">
<h2>Konu bazında</h2>
<table>
  <thead><tr><th>Konu</th><th>Başlangıç</th><th>Süre</th><th>Ort. ilgi</th><th>Ort. kafa karışıklığı</th><th>Zirve</th><th>Telefon</th></tr></thead>
  <tbody>${st.map((s) => `<tr class="${s === worst ? "worst" : ""}">
    <td><b>${esc(s.name)}</b></td><td>${fmt(s.start)}</td><td>${fmt(s.dur)}</td>
    <td>${r0(s.interest)}${bar(s.interest, "#1F3B8C")}</td>
    <td>${r0(s.confusion)}${bar(s.confusion, "#B8322A")}</td>
    <td>${r0(s.peak.confusion)} <span class="small">(${fmt(s.peak.t)})</span></td>
    <td>${s.phoneSec ? fmt(s.phoneSec) : "–"}</td></tr>`).join("")}</tbody>
</table>
${worst ? `<p class="small" style="margin-top:4px">Vurgulu satır: kafa karışıklığının en yüksek olduğu konu.</p>` : ""}
</div>

<div class="avoid">
<h2>Öneriler</h2>
<ol class="sugg">${sugg.map((s) => `<li>${s}</li>`).join("")}</ol>
</div>

${d.people ? `<div class="avoid">
<h2>Kişi bazında (anonim)</h2>
<table>
  <thead><tr><th>Kişi</th><th>Görüldüğü süre</th><th>Ort. ilgi</th><th>Ort. kafa karışıklığı</th><th>Ekrana bakma</th><th>Telefon</th><th>Baskın ifade</th></tr></thead>
  <tbody>${d.people.length ? d.people.map((p) => `<tr><td><b>Öğrenci ${p.id}</b></td><td>${fmt(p.seen)}</td>
    <td>${r0(p.interest)}${bar(p.interest, "#1F3B8C")}</td><td>${r0(p.confusion)}${bar(p.confusion, "#B8322A")}</td>
    <td>%${r0(p.looking)}</td><td>${p.phone >= 1 ? fmt(p.phone) : "–"}</td><td>${p.topEmo}</td></tr>`).join("")
    : `<tr><td colspan="7">En az 5 saniye görülen kişi yok.</td></tr>`}</tbody>
</table>
<p class="small" style="margin-top:4px">Numaralar anonimdir: kimse tanınmaz, yüz saklanmaz. Kişiler yalnızca bu oturumda ekrandaki konumlarıyla takip edilmiştir. Bu tablo not vermek için değil, sınıfın bir kısmının mı yoksa tamamının mı koptuğunu görmek içindir.</p>
</div>` : ""}

<div class="foot">
  <b>Yöntem.</b> Yüzler MediaPipe BlazeFace ile, telefonlar EfficientDet-Lite0 ile bulunur. Her yüzün ifadesi, FER2013 görüntüleri ve FER+ etiketleriyle eğitilmiş DersNabzı CNN modeliyle 7 duyguya ayrılır (test doğruluğu ${d.accuracy ? "%" + (d.accuracy * 100).toFixed(1).replace(".", ",") : "–"}).
  İlgi = ekrana dönüklük × ifade katsayısı, telefona bakan kişide %85 düşürülür. Kafa karışıklığı = kaş çatma ve gerginlikle ilişkili duyguların ağırlıklı toplamı. Bu ağırlıklar sezgiseldir, skorlar sınıfın genel eğilimini gösteren göstergelerdir; tek başına karar vermek için kullanılmamalıdır.
  <br><b>Gizlilik.</b> Tüm işlem tarayıcıda yapılmıştır; görüntü hiçbir sunucuya gönderilmemiş ve kaydedilmemiştir. · semihuzel.github.io/dersnabzi
</div>

</div></body></html>`;
}
