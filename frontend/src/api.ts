import type { Capture, Dataset, DatasetConfig, Reconstruction } from "./types";

/** Call the backend, or throw an Error carrying the backend's explanation. */
async function send(url: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(url, init).catch(() => {
    throw new Error("Cannot reach the backend.");
  });
  if (response.ok) return response;

  const detail = await response.json().then((body) => body.detail, () => null);
  if (!Array.isArray(detail)) throw new Error(detail || "Request failed.");

  // A list means the settings were rejected: name each field and what is wrong with it.
  const problems = detail.map((problem) => {
    const field = problem.loc.slice(1).join(".") || "settings";
    return `${field}: ${problem.msg}`;
  });
  throw new Error(problems.join("; "));
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await send(url, init);
  if (response.status === 204) return undefined as T;
  return response.json();
}

function jsonBody(method: string, body: unknown): RequestInit {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

export function listCaptures() {
  return request<Capture[]>("/api/captures");
}

export function createCapture(body: FormData) {
  return request<Capture>("/api/captures", { method: "POST", body });
}

export function deleteCapture(id: string) {
  return request<void>(`/api/captures/${id}`, { method: "DELETE" });
}

export function setFrameIncluded(captureId: string, frameName: string, included: boolean) {
  const url = `/api/captures/${captureId}/frames/${frameName}`;
  return request<Capture>(url, jsonBody("PUT", { included }));
}

export function listReconstructions(captureId: string) {
  return request<Reconstruction[]>(`/api/captures/${captureId}/reconstructions`);
}

export function startReconstruction(captureId: string) {
  return request<Reconstruction>(`/api/captures/${captureId}/reconstructions`, { method: "POST" });
}

export function reviewReconstruction(id: string, decision: "ACCEPTED" | "REJECTED") {
  const url = `/api/reconstructions/${id}/review`;
  return request<Reconstruction>(url, jsonBody("POST", { decision }));
}

export function deleteReconstruction(id: string) {
  return request<void>(`/api/reconstructions/${id}`, { method: "DELETE" });
}

export function getDataset(runId: string) {
  return request<Dataset | null>(`/api/reconstructions/${runId}/dataset`);
}

export function createDataset(runId: string, config: DatasetConfig) {
  return request<Dataset>(`/api/reconstructions/${runId}/dataset`, jsonBody("POST", config));
}

export function uploadView(runId: string, viewId: string, image: Blob, mask: Blob) {
  const body = new FormData();
  body.append("image", image, `${viewId}.jpg`);
  body.append("mask", mask, `${viewId}.png`);

  const url = `/api/reconstructions/${runId}/dataset/views/${viewId}`;
  return request<void>(url, { method: "PUT", body });
}

export function deleteView(runId: string, viewId: string) {
  const url = `/api/reconstructions/${runId}/dataset/views/${viewId}`;
  return request<void>(url, { method: "DELETE" });
}

export async function exportDataset(runId: string, filename: string) {
  const response = await send(`/api/reconstructions/${runId}/dataset/export`);

  const link = document.createElement("a");
  link.href = URL.createObjectURL(await response.blob());
  link.download = filename;
  link.click();
  URL.revokeObjectURL(link.href);
}
