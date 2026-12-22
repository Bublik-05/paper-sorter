// Draws the map: grey dots, group numbers, one chosen group.
// Full dot = main group, ring = the second group of a mixed paper.
const canvas = document.getElementById("map"), tip = document.getElementById("tip"), pick = document.getElementById("pick");
const pen = canvas.getContext("2d");
let papers = [], spots = [];

function draw() {
  const width = canvas.clientWidth, height = Math.max(320, Math.round(width * 0.6)), scale = window.devicePixelRatio || 1;
  canvas.style.height = height + "px";
  canvas.width = width * scale; canvas.height = height * scale;
  pen.setTransform(scale, 0, 0, scale, 0, 0);
  const xs = papers.map(p => p[0]), ys = papers.map(p => p[1]);
  const left = Math.min(...xs), right = Math.max(...xs), low = Math.min(...ys), high = Math.max(...ys);
  spots = papers.map(p => ({ x: 18 + (p[0] - left) / (right - left || 1) * (width - 36),
                             y: 14 + (p[1] - low) / (high - low || 1) * (height - 28), group: p[2], second: p[3], title: p[4] }));
  const chosen = Number(pick.value), size = papers.length > 1000 ? 2 : 4;
  const dot = (s, radius) => { pen.beginPath(); pen.arc(s.x, s.y, radius, 0, 7); };
  pen.fillStyle = "#a8a8a8";
  for (const s of spots) if (s.group !== chosen) { dot(s, size); pen.fill(); }
  pen.fillStyle = "#0000c0";
  for (const s of spots) if (s.group === chosen) { dot(s, size); pen.fill(); }
  pen.fillStyle = "#fff"; pen.strokeStyle = "#0000c0"; pen.lineWidth = 1.5;
  if (chosen) for (const s of spots) if (s.second === chosen) { dot(s, size + 1); pen.fill(); pen.stroke(); }
  pen.lineWidth = 1;
  // The number stands in the middle (median) of the group.
  const middle = list => list.sort((a, b) => a - b)[Math.floor(list.length / 2)];
  pen.font = "bold 16px Verdana, sans-serif"; pen.textAlign = "center"; pen.textBaseline = "middle";
  for (const group of new Set(spots.map(s => s.group))) {
    const own = spots.filter(s => s.group === group), x = middle(own.map(s => s.x)), y = middle(own.map(s => s.y));
    pen.fillStyle = "#ffffe1"; pen.fillRect(x - 14, y - 11, 28, 22);
    pen.strokeStyle = "#000"; pen.strokeRect(x - 14, y - 11, 28, 22);
    pen.fillStyle = "#000"; pen.fillText(group, x, y + 1);
  }
}

// "2. stars / galaxies / stellar" is already written in the list above the map.
const nameOf = group => pick.querySelector(`option[value="${group}"]`).textContent;

function near(event) {
  const box = canvas.getBoundingClientRect(), x = event.clientX - box.left, y = event.clientY - box.top;
  let best = null, distance = 12;
  for (const s of spots) { const d = Math.hypot(s.x - x, s.y - y); if (d < distance) { distance = d; best = s; } }
  return best;
}

canvas.onmousemove = event => {
  const s = near(event);
  tip.hidden = !s;
  if (!s) return;
  tip.textContent = `${s.title} (${canvas.dataset.groupLabel.toLowerCase()} ${nameOf(s.group)}${s.second ? "; " + canvas.dataset.secondLabel + " " + nameOf(s.second) : ""})`;
  tip.style.left = Math.max(0, Math.min(s.x + 10, canvas.clientWidth - tip.offsetWidth)) + "px";
  tip.style.top = (s.y + 14) + "px";
};
canvas.onmouseleave = () => tip.hidden = true;
canvas.onclick = event => { const s = near(event); if (s) location.href = "/group/" + s.group; };
pick.onchange = draw;
window.onresize = draw;
fetch("/map.json").then(answer => answer.json()).then(data => { papers = data; draw(); });
