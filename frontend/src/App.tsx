import { useState } from "react";

import { CapturePage } from "./CapturePage";
import { ConfigurePage } from "./ConfigurePage";
import { InspectPage } from "./InspectPage";
import { ReconstructPage } from "./ReconstructPage";
import type { Capture, Reconstruction } from "./types";
import "./styles.css";

const PAGES = ["Capture", "Reconstruct", "Configure", "Inspect"] as const;
type PageName = (typeof PAGES)[number];

export default function App() {
  const [page, setPage] = useState<PageName>("Capture");
  const [capture, setCapture] = useState<Capture>();
  const [run, setRun] = useState<Reconstruction>();

  const reachable = {
    Capture: true,
    Reconstruct: capture !== undefined,
    Configure: run !== undefined,
    Inspect: run !== undefined,
  };

  function openCapture(next: Capture) {
    if (next.id !== capture?.id) setRun(undefined);
    setCapture(next);
    setPage("Reconstruct");
  }

  function forgetCapture(id: string) {
    if (id !== capture?.id) return;
    setCapture(undefined);
    setRun(undefined);
  }

  function openRun(next: Reconstruction) {
    setRun(next);
    setPage("Configure");
  }

  function forgetRun(id: string) {
    if (id === run?.id) setRun(undefined);
  }

  return (
    <>
      <nav>
        <strong>VisionFoundry</strong>
        {PAGES.map((name) => (
          <button
            key={name}
            type="button"
            aria-current={name === page ? "page" : undefined}
            disabled={!reachable[name]}
            onClick={() => setPage(name)}
          >
            {name}
          </button>
        ))}
      </nav>
      <main>
        {page === "Capture" && <CapturePage onOpen={openCapture} onDelete={forgetCapture} />}
        {page === "Reconstruct" && (
          <ReconstructPage capture={capture!} onConfigure={openRun} onDelete={forgetRun} />
        )}
        {page === "Configure" && <ConfigurePage run={run!} onGenerate={() => setPage("Inspect")} />}
        {page === "Inspect" && <InspectPage run={run!} />}
      </main>
    </>
  );
}
