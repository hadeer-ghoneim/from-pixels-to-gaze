// Same-origin API: works locally and behind the Azure App Service domain.
const API = "";

const FEATURES = {
  luminance: "Luminance",
  local_contrast: "Local Contrast",
  gabor: "Gabor",
  gradients: "Gradients",
  color_opponency: "Color Opponency",
  center_surround: "Center-Surround",
  orientation_contrast: "Orientation Contrast",
  local_fft: "Local FFT",
};

const $ = (id) => document.getElementById(id);

let selected = null;

function setStatus(text, state = "") {
  $("status").textContent = text;
  $("status").className = state;
}


// Shows a real file from the API, or an explicit empty state.
function card(title, url, emptyText) {
  const figure = document.createElement("figure");
  const media = document.createElement(url ? "img" : "div");

  if (url) {
    media.src = url;
    media.alt = title;
  } else {
    media.className = "empty";
    media.textContent = emptyText;
  }

  const caption = document.createElement("figcaption");
  caption.append(title);

  if (url) {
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
  const url = (name) =>
    name
      ? `${API}/api/results/${result.analysis_id}/files/${encodeURIComponent(name)}`
      : null;

  const empty = result ? "Not computed yet" : "No result";

  $("features").replaceChildren(
    ...Object.entries(FEATURES).map(
      ([key, title]) => card(
        title,
        url(result?.feature_maps[key]),
        empty
      )
    )
  );

  const saliencyCards = [
    card(
      "Combined feature + center-prior saliency",
      url(result?.saliency_map),
      empty
    ),
    ...Object.entries(result?.additional_maps || {})
      .filter(
        ([title]) =>
          title === "Feature-only saliency (no center prior)"
      )
      .map(([title, filename]) => card(title, url(filename), empty)),
  ];

  $("saliency").replaceChildren(...saliencyCards);

  const details = Object.entries(result?.additional_maps || {})
    .filter(([title]) => title !== "Gaussian center prior")
    .map(([title, filename]) => card(title, url(filename), empty));

  $("details").replaceChildren(...details);

  const variants = result?.virtual_gaze_variants || {};
  const variantEntries = Object.entries(variants);

  const virtualAvailable =
    variantEntries.length > 0 ||
    Boolean(
      result?.virtual_gaze_map &&
      result?.virtual_fixations?.length
    );

  $("virtualGazeSection").hidden = !virtualAvailable;

  const scanpathCards = variantEntries.length
    ? variantEntries.map(
        ([key, value]) => card(
          value.label || key,
          url(value.map),
          empty
        )
      )
    : (
        virtualAvailable
          ? [
              card(
                "Combined feature + center-prior scanpath",
                url(result.virtual_gaze_map),
                empty
              ),
            ]
          : []
      );

  $("virtualGazeVisual").replaceChildren(...scanpathCards);

  const stats = $("virtualGazeStats");
  stats.replaceChildren();

  const shownVariants = variantEntries.length
    ? variantEntries
    : (
        virtualAvailable
          ? [[
              "combined_feature_center",
              {
                label: "Combined feature + center prior",
                fixations: result.virtual_fixations,
              },
            ]]
          : []
      );

  for (const [key, variant] of shownVariants) {
    const section = document.createElement("section");
    const heading = document.createElement("h3");

    heading.textContent =
      `${variant.label || key}: ${(variant.fixations || []).length} ranked virtual fixations`;

    section.append(heading);

    const table = document.createElement("div");
    table.className = "gaze-points";

    for (const point of (variant.fixations || [])) {
      const item = document.createElement("div");
      item.className = "gaze-point";

      item.textContent =
        `#${point.index}  ·  x: ${point.x}, y: ${point.y}  ·  estimated ${point.estimated_duration_ms} ms`;

      table.append(item);
    }

    section.append(table);
    stats.append(section);
  }

  if (virtualAvailable) {
    const note = $("virtualGazeNote");

    if (note) {
      note.textContent =
        result.virtual_gaze_note ||
        "Three spatial variants; the center prior changes peak selection, not the feature-only dwell-time heuristic.";
    }
  }

  const truth = Boolean(
    result?.ground_truth_available &&
    result.fixation_map
  );

  $("fixationSection").hidden = !truth;

  $("fixations").replaceChildren(
    ...(truth
      ? [card("Recorded fixations", url(result.fixation_map))]
      : [])
  );
}


function select(file) {
  if (!file || $("file").disabled) return;

  selected = null;
  $("analyze").disabled = true;
  $("preview").hidden = true;

  render(null);

  if (!["image/png", "image/jpeg"].includes(file.type)) {
    return setStatus("Choose a PNG or JPEG image.", "error");
  }

  if (file.size > 10 * 1024 * 1024) {
    return setStatus(
      "Choose an image of 10 MB or less.",
      "error"
    );
  }

  selected = file;

  URL.revokeObjectURL($("preview").src);
  $("preview").src = URL.createObjectURL(file);
  $("preview").hidden = false;

  $("analyze").disabled = false;

  setStatus(`Ready: ${file.name}`);
}


// Network and temporary server errors are marked so that polling
// can retry them without retrying the original analysis submission.
async function request(path, options) {
  let response;

  try {
    response = await fetch(API + path, options);
  } catch {
    const error = new Error(
      "The connection to the server was interrupted."
    );

    error.networkError = true;
    throw error;
  }

  const body = await response.json().catch(() => ({}));

  if (!response.ok) {
    const error = new Error(
      typeof body.detail === "string"
        ? body.detail
        : `Request failed (${response.status}).`
    );

    error.status = response.status;

    error.retryable = [
      408,
      429,
      500,
      502,
      503,
      504,
    ].includes(response.status);

    throw error;
  }

  return body;
}


function setProgress(progress, stage) {
  const panel = $("progressPanel");

  if (!panel) return;

  const value = Math.max(
    0,
    Math.min(100, Number(progress) || 0)
  );

  panel.hidden = false;

  $("progressFill").style.width = `${value}%`;
  $("progressPercent").textContent = `${value}%`;
  $("progressStage").textContent = stage || "Analyzing";

  $("progressTrack").setAttribute(
    "aria-valuenow",
    String(value)
  );
}


const delay = (ms) =>
  new Promise((resolve) => setTimeout(resolve, ms));


async function waitForAnalysis(analysisId) {
  const timeoutMs = 30 * 60 * 1000;
  const deadline = Date.now() + timeoutMs;

  let consecutiveFailures = 0;

  while (Date.now() < deadline) {
    try {
      const result = await request(
        `/api/results/${analysisId}`
      );

      consecutiveFailures = 0;

      setProgress(result.progress, result.stage);

      if (result.status === "completed") {
        return result;
      }

      if (result.status === "failed") {
        throw new Error(
          result.message || "Analysis failed."
        );
      }

      await delay(1500);

    } catch (error) {
      // A real analysis failure or a non-temporary HTTP error
      // should be shown immediately, not retried.
      if (!error.networkError && !error.retryable) {
        throw error;
      }

      consecutiveFailures += 1;

      const backoff = Math.min(
        1500 * (2 ** Math.min(consecutiveFailures - 1, 4)),
        15000
      );

      setStatus(
        "Connection interrupted. Reconnecting while the analysis continues...",
        "loading"
      );

      await delay(backoff);
    }
  }

  throw new Error(
    "The connection could not be restored within 30 minutes. " +
    "The analysis may still be running on the server. " +
    "Please check the result before submitting the image again."
  );
}


$("analyze").addEventListener("click", async () => {
  $("analyze").disabled = true;
  $("file").disabled = true;

  render(null);

  setProgress(0, "Uploading image...");
  setStatus("Uploading image", "loading");

  try {
    const form = new FormData();
    form.append("file", selected);

    const uploaded = await request(
      "/api/upload",
      {
        method: "POST",
        body: form,
      }
    );

    setProgress(0, "Starting analysis...");
    setStatus("Analysis started", "loading");

    await request(
      "/api/analyze",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          analysis_id: uploaded.analysis_id,
        }),
      }
    );

    const result = await waitForAnalysis(
      uploaded.analysis_id
    );

    render(result);

    setStatus(
      result.is_placeholder
        ? `Image received. ${result.message}`
        : "Analysis complete.",
      "success"
    );

  } catch (error) {
    setStatus(error.message, "error");

  } finally {
    $("analyze").disabled = false;
    $("file").disabled = false;
  }
});


$("file").addEventListener("change", (event) => {
  select(event.target.files[0]);
});


for (const type of [
  "dragenter",
  "dragover",
  "dragleave",
  "drop",
]) {
  $("drop").addEventListener(type, (event) => {
    event.preventDefault();

    $("drop").classList.toggle(
      "over",
      type === "dragenter" || type === "dragover"
    );

    if (type === "drop") {
      select(event.dataTransfer.files[0]);
    }
  });
}


// A file dropped outside the drop area must not navigate away.
for (const type of ["dragover", "drop"]) {
  window.addEventListener(type, (event) => {
    event.preventDefault();
  });
}


render(null);
