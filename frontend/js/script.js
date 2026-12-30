const API = "http://127.0.0.1:8000";
const FEATURES = {
  luminance: "Luminance", local_contrast: "Local Contrast", gabor: "Gabor",
  gradients: "Gradients", color_opponency: "Color Opponency",
  center_surround: "Center-Surround", orientation_contrast: "Orientation Contrast",
  local_fft: "Local FFT",
};
const $ = (id) => document.getElementById(id);
let selected = null;

function setStatus(text, state = "") {
  $("status").textContent = text;
  $("status").className = state;
}

// Shows a real file from the API, or an explicit empty state. Never a stand-in map.
function card(title, url, emptyText) {
  const figure = document.createElement("figure");
  const media = document.createElement(url ? "img" : "div");
  if (url) { media.src = url; media.alt = title; }
  else { media.className = "empty"; media.textContent = emptyText; }
  const caption = document.createElement("figcaption");
  caption.append(title);
  if (url) {
    // Keep the image URL inline; the query parameter requests a separate download response.
    const link = document.createElement("a");
    link.className = "download";
    link.href = `${url}?download=true`;
    link.textContent = "Download";
    caption.append(link);
  }
  figure.append(media, caption);
  return figure;
}

function render(result) {
  const url = (name) => name ? `${API}/api/results/${result.analysis_id}/files/${encodeURIComponent(name)}` : null;
  const empty = result ? "Not computed yet" : "No result";
  $("features").replaceChildren(...Object.entries(FEATURES).map(
    ([key, title]) => card(title, url(result?.feature_maps[key]), empty)));
  $("saliency").replaceChildren(card("Predicted saliency", url(result?.saliency_map), empty));
  const details = Object.entries(result?.additional_maps || {}).map(
    ([title, filename]) => card(title, url(filename), empty));
  $("details").replaceChildren(...details);
  const virtualAvailable = Boolean(result?.virtual_gaze_map && result?.virtual_fixations?.length);
  $("virtualGazeSection").hidden = !virtualAvailable;
  $("virtualGazeVisual").replaceChildren(...(virtualAvailable ? [card("Feature-driven ranked virtual scanpath", url(result.virtual_gaze_map), empty)] : []));
  const stats = $("virtualGazeStats");
  stats.replaceChildren();
  if (virtualAvailable) {
    const heading = document.createElement("h3");
    heading.textContent = `${result.virtual_fixations.length} ranked virtual fixations`;
    stats.append(heading);
    const table = document.createElement("div");
    table.className = "gaze-points";
    for (const point of result.virtual_fixations) {
      const item = document.createElement("div");
      item.className = "gaze-point";
      item.textContent = `#${point.index}  ·  x: ${point.x}, y: ${point.y}  ·  estimated ${point.estimated_duration_ms} ms  ·  dwell score ${point.dwell_score}`;
      table.append(item);
    }
    stats.append(table);
    const note = $("virtualGazeNote");
    if (note) note.textContent = result.virtual_gaze_note || "Feature-driven virtual path; estimated durations are not measured human durations.";
  }
  const truth = Boolean(result?.ground_truth_available && result.fixation_map);
  $("fixationSection").hidden = !truth;
  $("fixations").replaceChildren(...(truth ? [card("Recorded fixations", url(result.fixation_map))] : []));
}

function select(file) {
  if (!file || $("file").disabled) return;
  selected = null;
  $("analyze").disabled = true;
  $("preview").hidden = true;
  render(null);
  if (!["image/png", "image/jpeg"].includes(file.type)) return setStatus("Choose a PNG or JPEG image.", "error");
  if (file.size > 10 * 1024 * 1024) return setStatus("Choose an image of 10 MB or less.", "error");
  selected = file;
  URL.revokeObjectURL($("preview").src);
  $("preview").src = URL.createObjectURL(file);
  $("preview").hidden = false;
  $("analyze").disabled = false;
  setStatus(`Ready: ${file.name}`);
}

async function request(path, options) {
  let response;
  try { response = await fetch(API + path, options); }
  catch { throw new Error(`Cannot reach the backend at ${API}. Start it and try again.`); }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status}).`);
  return body;
}

$("analyze").addEventListener("click", async () => {
  $("analyze").disabled = $("file").disabled = true;
  render(null);
  setStatus("Analyzing image", "loading");
  try {
    const form = new FormData();
    form.append("file", selected);
    const uploaded = await request("/api/upload", { method: "POST", body: form });
    const result = await request("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ analysis_id: uploaded.analysis_id }),
    });
    render(result);
    setStatus(result.is_placeholder ? `Image received. ${result.message}` : "Analysis complete.", "success");
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    $("analyze").disabled = $("file").disabled = false;
  }
});

$("file").addEventListener("change", (event) => select(event.target.files[0]));
for (const type of ["dragenter", "dragover", "dragleave", "drop"]) {
  $("drop").addEventListener(type, (event) => {
    event.preventDefault();
    $("drop").classList.toggle("over", type === "dragenter" || type === "dragover");
    if (type === "drop") select(event.dataTransfer.files[0]);
  });
}
// A file dropped outside the drop area must not navigate away from the page.
for (const type of ["dragover", "drop"]) window.addEventListener(type, (e) => e.preventDefault());
render(null);
