import { useEffect, useRef, useState } from "react";
import * as SPLAT from "gsplat";

const HINT = "Drag to orbit, right-drag to pan, scroll to zoom";

export function SplatViewer({ object, scene }: { object: string; scene?: string | null }) {
  const [url, setUrl] = useState(object);
  const [status, setStatus] = useState("");
  const [full, setFull] = useState(false);
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const model = new SPLAT.Scene();
    const camera = new SPLAT.Camera();
    const renderer = new SPLAT.WebGLRenderer(canvas.current!);
    // Start slightly above and to the side, 4 object radii away; keyboard control off.
    const controls = new SPLAT.OrbitControls(camera, canvas.current!, 0.6, 0.5, 4, false);
    const resizer = new ResizeObserver(renderer.resize);
    resizer.observe(canvas.current!);
    let animation = 0;
    let closed = false;

    function draw() {
      controls.update();
      renderer.render(model, camera);
      animation = requestAnimationFrame(draw);
    }

    SPLAT.PLYLoader.LoadAsync(url, model, (loaded) => {
      if (!closed) setStatus(`Loading ${Math.round(loaded * 100)}%`);
    }).then(
      () => {
        if (closed) return;
        setStatus(HINT);
        draw();
      },
      () => {
        if (!closed) setStatus("The 3D model could not be loaded.");
      },
    );

    return () => {
      closed = true;
      cancelAnimationFrame(animation);
      resizer.disconnect();
      controls.dispose();
      renderer.dispose();
    };
  }, [url]);

  useEffect(() => {
    if (!full) return;
    function leave(event: KeyboardEvent) {
      if (event.key === "Escape") setFull(false);
    }
    addEventListener("keydown", leave);
    return () => removeEventListener("keydown", leave);
  }, [full]);

  return (
    <div className={full ? "viewer full" : "viewer"}>
      <canvas key={url} ref={canvas} />
      <footer>
        <span>{status}</span>
        {scene && (
          <button type="button" onClick={() => setUrl(url === object ? scene : object)}>
            {url === object ? "Show scene" : "Show object"}
          </button>
        )}
        <button type="button" onClick={() => setFull(!full)}>
          {full ? "Exit fullscreen" : "Fullscreen"}
        </button>
      </footer>
    </div>
  );
}
