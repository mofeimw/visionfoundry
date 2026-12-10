import { FormEvent, useEffect, useState } from "react";

import { createCapture, deleteCapture, listCaptures, setFrameIncluded } from "./api";
import { MIN_FRAMES, type Capture, type Frame } from "./types";

function details(capture: Capture) {
  const parts = [capture.class_name];
  if (capture.width && capture.height) parts.push(`${capture.width} × ${capture.height}`);
  if (capture.duration_seconds) parts.push(`${capture.duration_seconds.toFixed(1)} s`);
  return parts.join(" · ");
}

function included(capture: Capture) {
  return capture.frames.filter((frame) => frame.included).length;
}

function frameCount(capture: Capture) {
  const flagged = capture.frames.filter((frame) => frame.warnings.length > 0).length;
  const count = `${included(capture)} of ${capture.frames.length} frames`;
  return flagged > 0 ? `${count}, ${flagged} flagged` : count;
}

function canReconstruct(capture: Capture) {
  return capture.status === "READY" && included(capture) >= MIN_FRAMES;
}

export function CapturePage({ onOpen, onDelete }: {
  onOpen: (capture: Capture) => void;
  onDelete: (id: string) => void;
}) {
  const [captures, setCaptures] = useState<Capture[]>([]);
  const [reviewing, setReviewing] = useState("");
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const fail = (err: Error) => setError(err.message);

  useEffect(() => {
    listCaptures().then(setCaptures, fail);
  }, []);

  async function add(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const body = new FormData(form);
    const video = (body.get("files") as File).type.startsWith("video/");
    body.set("input_type", video ? "VIDEO" : "IMAGES");

    setError("");
    setUploading(true);

    try {
      const capture = await createCapture(body);
      setCaptures((current) => [capture, ...current]);
      form.reset();
    } catch (err) {
      fail(err as Error);
    } finally {
      setUploading(false);
    }
  }

  function toggle(capture: Capture, frame: Frame) {
    setFrameIncluded(capture.id, frame.name, !frame.included).then((updated) => {
      setCaptures((current) => current.map((old) => (old.id === updated.id ? updated : old)));
    }, fail);
  }

  function remove(capture: Capture) {
    if (!confirm(`Delete ${capture.name} and its reconstructions?`)) return;
    deleteCapture(capture.id).then(() => {
      setCaptures((current) => current.filter((old) => old.id !== capture.id));
      onDelete(capture.id);
    }, fail);
  }

  return (
    <>
      <header>
        <h1>Captures</h1>
        <p className="muted">Upload a video or photos of one object, recorded from every side.</p>
      </header>
      <form className="bar" onSubmit={add}>
        <input name="name" placeholder="Name" required />
        <input name="class_name" placeholder="Class label" required />
        <input name="files" type="file" accept="video/*,image/jpeg,image/png" multiple required />
        <button className="primary" disabled={uploading}>
          {uploading ? "Processing…" : "Upload"}
        </button>
      </form>
      {error && <p className="error" role="alert">{error}</p>}

      {captures.map((capture) => (
        <article key={capture.id}>
          <div className="bar">
            <img className="thumbnail" src={capture.frames[0]?.url} alt="" />
            <header>
              <h2>{capture.name}</h2>
              <p className="muted">{details(capture)}</p>
              <button
                type="button"
                className="quiet"
                onClick={() => setReviewing(reviewing === capture.id ? "" : capture.id)}
              >
                {reviewing === capture.id ? "▾" : "▸"} {frameCount(capture)}
              </button>
            </header>
            <button type="button" className="danger" onClick={() => remove(capture)}>
              Delete
            </button>
            <button
              type="button"
              disabled={!canReconstruct(capture)}
              onClick={() => onOpen(capture)}
            >
              Reconstruct
            </button>
          </div>
          {capture.error_message && <p className="error">{capture.error_message}</p>}
          {reviewing === capture.id && (
            <>
              <div className="frames">
                {capture.frames.map((frame) => (
                  <button
                    key={frame.name}
                    type="button"
                    className={frame.warnings.length > 0 ? "flagged" : undefined}
                    aria-pressed={frame.included}
                    title={frame.warnings.join("\n") || frame.name}
                    onClick={() => toggle(capture, frame)}
                  >
                    <img src={frame.url} loading="lazy" alt={frame.name} />
                  </button>
                ))}
              </div>
              <p className="muted">
                Click a frame to leave it out. Outlined frames are dark or blurry.
              </p>
            </>
          )}
        </article>
      ))}
    </>
  );
}
