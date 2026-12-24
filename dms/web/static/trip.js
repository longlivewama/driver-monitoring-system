import {draw} from "/static/boxes.js";
const $ = id => document.getElementById(id);

$("ask").onclick = () => $("sure").showModal();
$("keep").onclick = () => $("sure").close();

// still being checked
const wait = $("wait");
async function watch() {
  const answer = await fetch(`/trips/${wait.dataset.trip}/status`).catch(() => null);
  if (answer) {
    if (!answer.ok) return location.reload();
    const {status, progress, waiting} = await answer.json(), [bar, text] = wait.querySelector(".progress").children;
    if (status !== "queued" && status !== "working") return location.reload();
    bar.value = progress;
    text.textContent = status === "queued" ? (waiting ? `${waiting} before it` : "Starting") : Math.round(progress * 100) + "%";
  }
  setTimeout(watch, 1000);
}
if (wait) watch();

// timeline
const lanes = document.querySelector(".lanes");
if (lanes) {
  const total = Number(lanes.dataset.seconds) || 1;
  for (const mark of lanes.querySelectorAll(".mark")) {
    mark.style.left = Math.min(99, 100 * mark.dataset.start / total) + "%";
    mark.style.width = Math.min(100 - 100 * mark.dataset.start / total, 100 * (mark.dataset.end - mark.dataset.start) / total) + "%";
  }
}

// video with boxes
const player = $("player");
if (player) {
  const video = player.querySelector("video"), layer = player.querySelector(".boxes"), show = $("show");
  let track = [];
  const paint = () => {
    let low = 0, high = track.length - 1; // the last look at or before this moment
    while (low < high) {
      const mid = Math.ceil((low + high) / 2);
      if (track[mid][0] <= video.currentTime + 0.05) low = mid; else high = mid - 1;
    }
    draw(layer, show.checked && track.length ? track[low][1] : null);
  };
  fetch(`/trips/${player.dataset.trip}/track`).then(r => r.ok ? r.json() : []).then(t => { track = t; paint(); });
  const follow = () => { paint(); if (!video.paused) requestAnimationFrame(follow); };
  video.addEventListener("play", follow);
  video.addEventListener("seeked", paint);
  show.addEventListener("change", paint);

  const jump = second => {
    video.currentTime = Math.max(0, second - 0.5);
    player.scrollIntoView({block: "nearest"});
    video.play().catch(() => {});
  };
  for (const button of document.querySelectorAll("[data-start]")) button.addEventListener("click", () => jump(Number(button.dataset.start)));
  const wanted = location.hash.match(/^#t=([\d.]+)$/);
  if (wanted) video.addEventListener("loadedmetadata", () => { video.currentTime = Number(wanted[1]); }, {once: true});
} else {
  for (const mark of document.querySelectorAll(".mark")) mark.disabled = true; // a live session has no video to jump to
}
