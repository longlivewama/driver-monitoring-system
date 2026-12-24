// Draws what the app sees on top of a video. Boxes are in shares of the picture, 0 to 1.
export const titles = {drowsy: "Eyes closed", phone: "Phone", smoking: "Smoking", drinking: "Drink", distracted: "Looking away"};

export function draw(layer, state) {
  layer.replaceChildren(...(state ? state.boxes : []).map(([kind, , x1, y1, x2, y2]) => {
    const box = document.createElement("div"), name = document.createElement("span");
    box.className = "box" + (state.on.includes(kind) ? " on" : "") + (y1 < 0.06 ? " low" : "");
    Object.assign(box.style, {left: x1 * 100 + "%", top: y1 * 100 + "%", width: (x2 - x1) * 100 + "%", height: (y2 - y1) * 100 + "%"});
    name.textContent = titles[kind] || kind;
    box.append(name);
    return box;
  }));
}

export const clock = s => Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");
