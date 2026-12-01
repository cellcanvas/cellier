// Gaussian splat control ESM: one row per entry of `state.rows`.  The Python
// side syncs `state` (rows, their values, which are hidden, and why the last
// edit was refused); an action is reported by setting `edit`.
//
// Rows are built once and then updated in place, so a slider is not destroyed
// while it is dragged.  They are built again only when their list changes; a
// contrast slider's bounds are set in place.

// The shortest the contrast track may be, in pixels; mirrors
// cellier.gui._image_controls.MIN_TRACK_WIDTH_PX.
const MIN_TRACK_WIDTH_PX = 120;

const THROTTLE_MS = 50;

function throttled(fn) {
  let timer = null;
  let pending = null;
  const tick = () => {
    if (pending === null) {
      timer = null;
      return;
    }
    const value = pending;
    pending = null;
    fn(value);
    timer = setTimeout(tick, THROTTLE_MS);
  };
  return (value) => {
    if (timer === null) {
      fn(value);
      timer = setTimeout(tick, THROTTLE_MS);
    } else {
      pending = value;
    }
  };
}

// Each maker returns { el, apply(value), bounds(row)? }.

function makeBool(row, send) {
  const el = document.createElement("input");
  el.type = "checkbox";
  el.addEventListener("change", () => send(el.checked));
  return { el, apply: (v) => { el.checked = Boolean(v); } };
}

function makeChoice(row, send) {
  const el = document.createElement("select");
  el.className = "cellier-gaussian-splat-select";
  for (const name of row.choices) {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = name;
    el.appendChild(option);
  }
  el.addEventListener("change", () => send(el.value));
  return { el, apply: (v) => { el.value = v; } };
}

function makeSlider(row, send) {
  const el = document.createElement("div");
  el.className = "cellier-gaussian-splat-inline";
  const input = document.createElement("input");
  input.type = "range";
  input.min = row.low;
  input.max = row.high;
  input.step = "any";
  const readout = document.createElement("span");
  readout.className = "cellier-gaussian-splat-readout";
  el.append(input, readout);
  let dragging = false;
  const slow = throttled(send);
  const text = () => { readout.textContent = Number(input.value).toFixed(row.decimals); };
  input.addEventListener("input", () => {
    dragging = true;
    text();
    slow(Number(input.value));
  });
  input.addEventListener("change", () => {
    dragging = false;
    send(Number(input.value));
  });
  return {
    el,
    apply(v) {
      // While the thumb is held it already shows the newest value.
      if (dragging) return;
      input.value = v;
      text();
    },
  };
}

function makeRange(row, send) {
  let decimals = row.decimals;
  const el = document.createElement("div");
  el.className = "cellier-gaussian-splat-range";
  const readouts = document.createElement("div");
  readouts.className = "cellier-gaussian-splat-range-values";
  const lowText = document.createElement("span");
  const highText = document.createElement("span");
  readouts.append(lowText, highText);
  const track = document.createElement("div");
  track.className = "cellier-gaussian-splat-track";
  track.style.minWidth = `${MIN_TRACK_WIDTH_PX}px`;
  const rail = document.createElement("div");
  rail.className = "cellier-gaussian-splat-rail";
  const fill = document.createElement("div");
  fill.className = "cellier-gaussian-splat-fill";
  const low = document.createElement("input");
  const high = document.createElement("input");
  for (const input of [low, high]) {
    input.type = "range";
    input.step = "any";
  }
  low.dataset.role = "low";
  high.dataset.role = "high";
  track.append(rail, fill, low, high);
  el.append(readouts, track);
  let dragging = false;
  const slow = throttled(send);
  const current = () => [Number(low.value), Number(high.value)];
  function paint() {
    const start = Number(low.min);
    const span = Number(low.max) - start || 1;
    fill.style.left = `${((Number(low.value) - start) / span) * 100}%`;
    fill.style.right = `${((Number(low.max) - Number(high.value)) / span) * 100}%`;
    lowText.textContent = Number(low.value).toFixed(decimals);
    highText.textContent = Number(high.value).toFixed(decimals);
  }
  low.addEventListener("input", () => {
    dragging = true;
    if (Number(low.value) > Number(high.value)) low.value = high.value;
    paint();
    slow(current());
  });
  high.addEventListener("input", () => {
    dragging = true;
    if (Number(high.value) < Number(low.value)) high.value = low.value;
    paint();
    slow(current());
  });
  for (const input of [low, high]) {
    input.addEventListener("change", () => {
      dragging = false;
      send(current());
    });
  }
  const control = {
    el,
    bounds(next) {
      decimals = next.decimals;
      for (const input of [low, high]) {
        input.min = next.low;
        input.max = next.high;
      }
    },
    apply(v) {
      if (dragging) return;
      low.value = v[0];
      high.value = v[1];
      paint();
    },
  };
  control.bounds(row);
  return control;
}

function makeNumbers(row, send) {
  const el = document.createElement("div");
  el.className = "cellier-gaussian-splat-numbers";
  const inputs = row.labels.map((name) => {
    const cell = document.createElement("label");
    if (name) cell.append(`${name} `);
    const input = document.createElement("input");
    input.type = "number";
    input.step = String(10 ** (1 - row.decimals));
    cell.appendChild(input);
    el.appendChild(cell);
    return input;
  });
  let shown = row.labels.map(() => 0);
  inputs.forEach((input) => {
    input.addEventListener("change", () => {
      const next = inputs.map((i) => (i.value === "" ? NaN : Number(i.value)));
      const good = next.every((v) => Number.isFinite(v) && v >= row.low && v <= row.high);
      if (good) send(next);
      // An unreadable number is not sent, so nothing would draw over it.
      else control.apply(shown);
    });
  });
  const control = {
    el,
    apply(v) {
      shown = v;
      inputs.forEach((input, i) => {
        const text = String(Number(Number(v[i]).toFixed(row.decimals)));
        if (input.value === "" || Number(input.value) !== Number(text)) input.value = text;
      });
    },
  };
  return control;
}

function makeColor(row, send) {
  const el = document.createElement("input");
  el.type = "color";
  // `change`, not `input`: one edit when the picker closes.
  el.addEventListener("change", () => send(el.value));
  return { el, apply: (v) => { if (el.value !== v) el.value = v; } };
}

const MAKERS = {
  bool: makeBool,
  choice: makeChoice,
  slider: makeSlider,
  range: makeRange,
  numbers: makeNumbers,
  color: makeColor,
};

function shapeOf(row) {
  // What cannot be changed in place.
  if (row.kind !== "range") return JSON.stringify(row);
  return JSON.stringify([row.id, row.section, row.label, row.kind]);
}

function render({ model, el }) {
  el.classList.add("cellier-gaussian-splat");
  let serial = 0;

  const heading = document.createElement("div");
  heading.className = "cellier-gaussian-splat-title";
  const body = document.createElement("div");
  body.className = "cellier-gaussian-splat-body";
  const error = document.createElement("div");
  error.className = "cellier-gaussian-splat-error";
  el.append(heading, body, error);

  function send(row, value) {
    serial += 1;
    model.set("edit", { row, value, serial });
    model.save_changes();
  }

  let built = "";
  let controls = {}; // row id -> { root, control }

  function build(rows) {
    body.replaceChildren();
    controls = {};
    let section = null;
    let parent = null;
    for (const row of rows) {
      if (row.kind === "button") {
        const button = document.createElement("button");
        button.textContent = row.label;
        button.title = row.tooltip;
        button.dataset.row = row.id;
        button.addEventListener("click", () => send(row.id, null));
        body.appendChild(button);
        controls[row.id] = { root: button, control: null };
        section = null;
        parent = null;
        continue;
      }
      if (parent === null || row.section !== section) {
        section = row.section;
        parent = document.createElement("div");
        parent.className = "cellier-gaussian-splat-section";
        if (section) {
          const name = document.createElement("div");
          name.className = "cellier-gaussian-splat-section-title";
          name.textContent = section;
          parent.appendChild(name);
        }
        body.appendChild(parent);
      }
      const root = document.createElement("div");
      root.className = "cellier-app-row";
      root.title = row.tooltip;
      root.dataset.row = row.id;
      const label = document.createElement("label");
      label.className = "cellier-app-label";
      label.textContent = row.label;
      const control = MAKERS[row.kind](row, (value) => send(row.id, value));
      root.append(label, control.el);
      parent.appendChild(root);
      controls[row.id] = { root, control };
    }
  }

  function draw() {
    const state = model.get("state");
    const rows = state.rows || [];
    const shape = rows.map(shapeOf).join("\n");
    if (shape !== built) {
      build(rows);
      built = shape;
    }
    const hidden = new Set(state.hidden || []);
    for (const row of rows) {
      const { root, control } = controls[row.id];
      root.style.display = hidden.has(row.id) ? "none" : "";
      if (control === null) continue;
      if (control.bounds) control.bounds(row);
      control.apply(state.values[row.id]);
    }
    error.textContent = state.error || "";
    error.style.display = state.error ? "" : "none";
  }

  function drawTitle() {
    heading.textContent = model.get("title");
  }

  model.on("change:state", draw);
  model.on("change:title", drawTitle);
  drawTitle();
  draw();
}

export default { render };
