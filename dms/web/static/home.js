const $ = id => document.getElementById(id);
const drop = $("drop"), file = $("file"), sending = $("sending"), problem = $("problem");

function fail(text) {
  sending.hidden = true;
  problem.textContent = text;
  problem.hidden = false;
  file.value = "";
  file.disabled = false;
}

function send(video) {
  if (!video || file.disabled) return;
  problem.hidden = true;
  if (video.size > 1024 ** 3) return fail("The video is larger than 1 GB. Cut it into parts.");
  const [bar, text] = sending.children, request = new XMLHttpRequest();
  sending.hidden = false;
  file.disabled = true;
  request.upload.onprogress = e => { bar.value = e.loaded / e.total; text.textContent = Math.round(100 * e.loaded / e.total) + "%"; };
  request.onerror = () => fail("The app did not answer. Check that it is still running, then try again.");
  request.onload = () => {
    let answer = {};
    try { answer = JSON.parse(request.responseText); } catch { /* not from our code */ }
    if (request.status === 200) location.href = "/trips/" + answer.trip;
    else if (request.status === 401) location.href = "/login";
    else fail(answer.detail || "The upload did not work. Try again.");
  };
  request.open("POST", "/upload");
  request.setRequestHeader("X-File-Name", encodeURIComponent(video.name));
  request.send(video);
}

file.addEventListener("change", () => send(file.files[0]));
for (const name of ["dragover", "dragleave", "drop"]) {
  drop.addEventListener(name, e => { e.preventDefault(); drop.classList.toggle("over", name === "dragover"); });
}
drop.addEventListener("drop", e => send(e.dataTransfer.files[0]));

// rows that are still being checked
const watched = [...document.querySelectorAll("[data-watch]")];
async function watch() {
  for (const cell of watched) {
    const answer = await fetch(`/trips/${cell.dataset.watch}/status`).catch(() => null);
    if (!answer) continue;
    if (!answer.ok) return location.reload();
    const {status, progress} = await answer.json();
    if (status === "working") cell.textContent = `Checking ${Math.round(progress * 100)}%`;
    else if (status !== "queued") return location.reload();
  }
  setTimeout(watch, 1500);
}
if (watched.length) watch();
