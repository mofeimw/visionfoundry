import { useEffect, useState } from "react";

import {
  deleteReconstruction,
  listReconstructions,
  reviewReconstruction,
  startReconstruction,
} from "./api";
import { SplatViewer } from "./SplatViewer";
import type { Capture, Reconstruction } from "./types";

const STAGES = {
  POSE_ESTIMATION: "Estimating camera poses",
  SPLATTING: "Training the model",
  ISOLATION: "Isolating the object",
};

function isActive(run: Reconstruction) {
  return run.status === "QUEUED" || run.status === "PROCESSING";
}

function statusOf(run: Reconstruction) {
  if (run.status === "QUEUED") return "Queued";
  if (run.status === "PROCESSING") return STAGES[run.stage];
  if (run.status === "FAILED") return "Failed";
  if (run.review === "PENDING") return "Ready for review";
  return run.review === "ACCEPTED" ? "Accepted" : "Rejected";
}

function started(run: Reconstruction) {
  return new Date(run.created_at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
}

function duration(seconds: number) {
  const whole = Math.round(seconds);
  return whole < 60 ? `${whole} s` : `${Math.floor(whole / 60)} min ${whole % 60} s`;
}

function summary(run: Reconstruction) {
  if (isActive(run)) return statusOf(run);

  const frames = `${run.registered_frames} of ${run.input_frames} frames registered`;
  const parts = [statusOf(run), frames];
  if (run.gaussian_count) parts.push(`${run.gaussian_count.toLocaleString()} Gaussians`);
  parts.push(duration(run.processing_seconds));
  return parts.join(" · ");
}

export function ReconstructPage({ capture, onConfigure, onDelete }: {
  capture: Capture;
  onConfigure: (run: Reconstruction) => void;
  onDelete: (id: string) => void;
}) {
  const [runs, setRuns] = useState<Reconstruction[]>([]);
  const [viewed, setViewed] = useState("");
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const fail = (err: Error) => setError(err.message);
  const active = runs.some(isActive);
  const shown = runs.find((run) => run.id === viewed) ?? runs.find((run) => run.model_url);

  useEffect(() => {
    const load = () => listReconstructions(capture.id).then(setRuns, fail);
    load();
    if (!active) return;

    const timer = setInterval(load, 2000);
    return () => clearInterval(timer);
  }, [capture.id, active]);

  function start() {
    setError("");
    setStarting(true);
    startReconstruction(capture.id)
      .then((run) => setRuns((current) => [run, ...current]), fail)
      .finally(() => setStarting(false));
  }

  function review(run: Reconstruction, decision: "ACCEPTED" | "REJECTED") {
    reviewReconstruction(run.id, decision).then((updated) => {
      setRuns((current) => current.map((old) => (old.id === updated.id ? updated : old)));
      if (decision === "ACCEPTED") onConfigure(updated);
    }, fail);
  }

  function remove(run: Reconstruction) {
    if (!confirm("Delete this reconstruction and its dataset?")) return;
    deleteReconstruction(run.id).then(() => {
      setRuns((current) => current.filter((old) => old.id !== run.id));
      onDelete(run.id);
    }, fail);
  }

  return (
    <>
      <div className="bar">
        <header>
          <h1>{capture.name}</h1>
          <p className="muted">{capture.class_name}</p>
        </header>
        <button type="button" disabled={active || starting} onClick={start}>
          Start reconstruction
        </button>
      </div>
      {error && <p className="error" role="alert">{error}</p>}
      {runs.length === 0 && <p className="muted">No reconstructions yet.</p>}

      {runs.map((run) => (
        <article key={run.id}>
          <div className="bar">
            <header>
              <h2>{started(run)}</h2>
              <p className="muted">{summary(run)}</p>
            </header>
            {!isActive(run) && (
              <button type="button" className="danger" onClick={() => remove(run)}>Delete</button>
            )}
            {run.model_url && run !== shown && (
              <button type="button" onClick={() => setViewed(run.id)}>View</button>
            )}
            {run.status === "READY" && run.review === "PENDING" && (
              <>
                <button type="button" onClick={() => review(run, "REJECTED")}>Reject</button>
                <button type="button" className="primary" onClick={() => review(run, "ACCEPTED")}>
                  Accept
                </button>
              </>
            )}
            {run.review === "ACCEPTED" && (
              <button type="button" className="primary" onClick={() => onConfigure(run)}>
                Configure dataset
              </button>
            )}
          </div>
          {isActive(run) && <progress value={run.progress} />}
          {run.error_message && <p className="error">{run.error_message}</p>}
          {run.warnings.map((warning) => <p key={warning} className="muted">{warning}</p>)}
          {run === shown && (
            <SplatViewer key={run.id} object={run.model_url!} scene={run.scene_url} />
          )}
        </article>
      ))}
    </>
  );
}
