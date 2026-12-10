import { useEffect, useState } from "react";

import { deleteView, exportDataset, getDataset, uploadView } from "./api";
import { renderViews } from "./render";
import type { Dataset, LabelledView, Reconstruction } from "./types";

const FLAG_LABELS = { truncated: "Cut off by the frame", object_not_visible: "Object not visible" };

const percent = (value: number, of: number) => `${(100 * value) / of}%`;

function ViewTile({ view, showBox, showMask, onDelete }: {
  view: LabelledView;
  showBox: boolean;
  showMask: boolean;
  onDelete: () => void;
}) {
  const caption = view.flags.map((flag) => FLAG_LABELS[flag]).join(" · ") || view.id;

  return (
    <figure>
      <div className="view">
        <img src={view.image_url} loading="lazy" alt={view.id} />
        {showMask && view.mask_url && (
          <div className="mask" style={{ maskImage: `url(${view.mask_url})` }} />
        )}
        {showBox && view.bbox && (
          <div
            className="box"
            style={{
              left: percent(view.bbox[0], view.width),
              top: percent(view.bbox[1], view.height),
              width: percent(view.bbox[2], view.width),
              height: percent(view.bbox[3], view.height),
            }}
          />
        )}
      </div>
      <figcaption>
        <span>{caption}</span>
        <button type="button" className="danger" onClick={onDelete}>Delete</button>
      </figcaption>
    </figure>
  );
}

export function InspectPage({ run }: { run: Reconstruction }) {
  const [dataset, setDataset] = useState<Dataset | null>();
  const [rendering, setRendering] = useState(false);
  const [stopped, setStopped] = useState(false);
  const [showBox, setShowBox] = useState(true);
  const [showMask, setShowMask] = useState(true);
  const [error, setError] = useState("");
  const [exported, setExported] = useState("");
  const fail = (err: Error) => setError(err.message);

  // Render every planned view that has no image yet. Stopping, or leaving the page, ends the
  // work after the image in progress; resuming picks up where it stopped.
  useEffect(() => {
    if (stopped) return;
    let cancelled = false;

    async function generate() {
      const current = await getDataset(run.id);
      if (cancelled) return;
      setDataset(current);
      if (!current) return;

      const done = new Set(current.views.map((view) => view.id));
      const pending = current.planned.filter((view) => !done.has(view.id));
      if (pending.length === 0) return;

      setRendering(true);
      for await (const { view, image, mask } of renderViews(run.model_url!, pending)) {
        if (cancelled) break;
        await uploadView(run.id, view.id, image, mask);
        if (cancelled) break;
        setDataset(await getDataset(run.id));
      }
    }

    generate()
      .catch((err) => {
        if (cancelled) return;
        fail(err);
        setStopped(true);
      })
      .finally(() => {
        if (!cancelled) setRendering(false);
      });

    return () => {
      cancelled = true;
      setRendering(false);
    };
  }, [run.id, run.model_url, stopped]);

  if (dataset === undefined) return error ? <p className="error" role="alert">{error}</p> : null;
  if (dataset === null) {
    return <p className="muted">No dataset yet. Generate one on the Configure page.</p>;
  }

  const views = dataset.views;
  const planned = dataset.planned.length;
  const labelled = views.filter((view) => view.bbox).length;
  const flagged = views.filter((view) => view.flags.length > 0).length;

  function remove(view: LabelledView) {
    deleteView(run.id, view.id)
      .then(() => getDataset(run.id))
      .then(setDataset, fail);
  }

  function exportZip() {
    setExported("");
    exportDataset(run.id, `${dataset!.class_label}_dataset.zip`).then(
      () => setExported(`Exported ${labelled} images.`),
      fail,
    );
  }

  function resume() {
    setError("");
    setStopped(false);
  }

  return (
    <>
      <div className="bar">
        <header>
          <h1>{dataset.class_label}</h1>
          <p className="muted">
            {views.length} of {planned} images{flagged > 0 && ` · ${flagged} flagged`}
          </p>
        </header>
        <label>
          <input
            type="checkbox"
            checked={showBox}
            onChange={(event) => setShowBox(event.target.checked)}
          />
          Boxes
        </label>
        <label>
          <input
            type="checkbox"
            checked={showMask}
            onChange={(event) => setShowMask(event.target.checked)}
          />
          Masks
        </label>
        {rendering && <button type="button" onClick={() => setStopped(true)}>Stop</button>}
        {stopped && views.length < planned && (
          <button type="button" onClick={resume}>Resume</button>
        )}
        <button
          type="button"
          className="primary"
          disabled={rendering || labelled === 0}
          onClick={exportZip}
        >
          Export {labelled} images
        </button>
      </div>
      {rendering && <progress max={planned} value={views.length} />}
      {stopped && !error && views.length < planned && (
        <p className="muted" role="status">
          Rendering stopped. Resume to render the remaining images.
        </p>
      )}
      {error && <p className="error" role="alert">{error}</p>}
      {exported && <p className="muted" role="status">{exported}</p>}

      <div className="views">
        {views.map((view) => (
          <ViewTile
            key={view.id}
            view={view}
            showBox={showBox}
            showMask={showMask}
            onDelete={() => remove(view)}
          />
        ))}
      </div>
    </>
  );
}
