import {clock, draw} from "/static/boxes.js";
const $ = id => document.getElementById(id);
const live = $("live"), video = live.querySelector("video"), layer = live.querySelector(".boxes"), screen = live.querySelector(".screen");
const warning = live.querySelector(".warning"), hint = live.querySelector(".hint"), start = $("start"), log = $("log");
const rows = [...live.querySelectorAll("[data-kind]")], canvas = document.createElement("canvas");
const title = Object.fromEntries(rows.map(r => [r.dataset.kind, r.querySelector("span").textContent]));
let trip = null, camera = null, audio = null, alerts = 0;

function fail(text) {
  $("problem").textContent = text;
  $("problem").hidden = !text;
}

function tone(at, hz, volume, shape) {
  const note = audio.createOscillator(), gain = audio.createGain();
  note.type = shape;
  note.frequency.value = hz;
  gain.gain.setValueAtTime(volume, at);
  gain.gain.setValueAtTime(volume, at + 0.17);
  gain.gain.linearRampToValueAtTime(0, at + 0.2);
  note.connect(gain).connect(audio.destination);
  note.start(at);
  note.stop(at + 0.2);
}

// drowsiness: three clear beeps; sleeping: a loud two-note alarm; everything else: two soft beeps
function sound(kind) {
  if (!audio || !$("sound").checked) return;
  const now = audio.currentTime;
  if (kind === "asleep") {
    for (let i = 0; i < 12; i++) tone(now + i * 0.2, i % 2 ? 1500 : 950, 1, "square");
  } else {
    const drowsy = kind === "drowsy";
    for (let i = 0; i < (drowsy ? 3 : 2); i++) tone(now + i * 0.3, 880, drowsy ? 0.5 : 0.25, "sine");
  }
}

function show(state) {
  draw(layer, state);
  const on = state ? state.on : [];
  for (const row of rows) {
    const active = on.includes(row.dataset.kind);
    row.classList.toggle("on", active);
    row.querySelector("b").textContent = active ? "Alert" : state ? "OK" : "–";
    row.style.setProperty("--level", `${Math.round(100 * (state?.level[row.dataset.kind] ?? 0))}%`);
  }
  const seen = found => found ? "seen" : "not seen";
  $("sees").textContent = state ? `Driver: ${seen(state.sees.driver)} · Face: ${seen(state.sees.face)}` : "";
  // a sleeping driver is drowsy too: the banner names only the stronger one
  const text = on.filter(kind => !(kind === "drowsy" && on.includes("asleep"))).map(kind => title[kind]).join(" · ");
  if (warning.textContent !== text) warning.textContent = text;
  warning.hidden = !text;
  if (!state) return;
  $("clock").textContent = clock(state.second);
  for (const alert of state.started) {
    if (!alerts++) log.replaceChildren();
    const line = document.createElement("li");
    line.textContent = `${clock(alert.start)}  ${alert.title}`;
    log.prepend(line);
    sound(alert.kind);
  }
}

function picture() {
  const scale = Math.min(1, 1280 / video.videoWidth);
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise(done => canvas.toBlob(done, "image/jpeg", 0.92));
}

async function run(mine) {
  const gap = 1000 / live.dataset.fps;
  while (trip === mine) {
    const began = performance.now();
    try {
      const answer = await fetch(`/live/${mine}/frame`, {method: "POST", body: await picture()});
      const body = await answer.json();
      if (trip !== mine) return;
      if (!answer.ok) throw new Error(body.detail);
      show(body);
    } catch (problem) {
      if (trip !== mine) return;
      stop();
      return fail(problem instanceof TypeError ? "The app did not answer. Check that it is still running, then start again." : problem.message);
    }
    await new Promise(done => setTimeout(done, Math.max(0, gap - (performance.now() - began))));
  }
}

const cameraProblems = {
  NotAllowedError: "The browser is not allowed to use the camera. Allow it for this page, then press Start.",
  NotFoundError: "No camera was found. Connect one, then press Start.",
  NotReadableError: "Another app is using the camera. Close it, then press Start."};

async function begin() {
  fail("");
  start.disabled = true;
  audio ??= new AudioContext(); // made while the click is being handled, or some browsers stay silent
  audio.resume();
  try {
    camera = await navigator.mediaDevices.getUserMedia({video: {width: {ideal: 1280}, height: {ideal: 720}, facingMode: "user"}});
    video.srcObject = camera;
    await video.play();
    const answer = await fetch("/live/start", {method: "POST"});
    if (!answer.ok) throw new Error((await answer.json()).detail);
    trip = (await answer.json()).trip;
  } catch (problem) {
    camera?.getTracks().forEach(t => t.stop());
    start.disabled = false;
    return fail(cameraProblems[problem.name] || problem.message || "The camera could not be started.");
  }
  camera.getVideoTracks()[0].addEventListener("ended", () => { if (trip) { stop(); fail("The camera was disconnected."); } });
  alerts = 0;
  const first = document.createElement("li");
  first.className = "soft";
  first.textContent = "No alerts yet.";
  log.replaceChildren(first);
  hint.hidden = true;
  screen.classList.add("running");
  start.disabled = false;
  start.textContent = "Stop";
  start.classList.remove("main");
  run(trip);
}

function stop() {
  const ended = trip;
  trip = null;
  fetch(`/live/${ended}/stop`, {method: "POST", keepalive: true}).catch(() => {});
  camera.getTracks().forEach(t => t.stop());
  video.srcObject = null;
  show(null);
  hint.hidden = false;
  screen.classList.remove("running");
  start.textContent = "Start";
  start.classList.add("main");
  const line = document.createElement("li"), link = document.createElement("a");
  link.href = "/trips/" + ended;
  link.textContent = "Open this session";
  line.append(link);
  log.append(line);
}

start.addEventListener("click", () => trip ? stop() : begin());
addEventListener("pagehide", () => { if (trip) stop(); });
