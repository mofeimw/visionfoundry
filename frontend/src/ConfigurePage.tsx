import { FormEvent, useEffect, useState } from "react";

import { createDataset, getDataset } from "./api";
import { SplatViewer } from "./SplatViewer";
import type { Dataset, DatasetConfig, Reconstruction } from "./types";

const DEFAULTS: DatasetConfig = {
  count: 50,
  width: 640,
  height: 480,
  fov_degrees: 50,
  distance_min: 2.5,
  distance_max: 4,
  elevation_min: 10,
  elevation_max: 60,
  brightness_min: 0.85,
  brightness_max: 1.15,
  backgrounds: [],
  seed: 0,
};

type NumberName = Exclude<keyof DatasetConfig, "backgrounds">;

const ROWS: [string, ...NumberName[]][] = [
  ["Images", "count"],
  ["Width and height (px)", "width", "height"],
  ["Seed", "seed"],
  ["Field of view (°)", "fov_degrees"],
  ["Distance (object radii)", "distance_min", "distance_max"],
  ["Elevation (°)", "elevation_min", "elevation_max"],
  ["Brightness", "brightness_min", "brightness_max"],
];

export function ConfigurePage({ run, onGenerate }: {
  run: Reconstruction;
  onGenerate: () => void;
}) {
  const [dataset, setDataset] = useState<Dataset | null>();
  const [backgrounds, setBackgrounds] = useState<string[]>([]);
  const [error, setError] = useState("");
  const fail = (err: Error) => setError(err.message);
  const saved = dataset?.config ?? DEFAULTS;

  useEffect(() => {
    getDataset(run.id).then((found) => {
      setDataset(found);
      setBackgrounds(found?.config.backgrounds ?? []);
    }, fail);
  }, [run.id]);

  function generate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (dataset && !confirm("Replace the existing dataset?")) return;

    const settings: Record<string, number> = {};
    for (const [name, value] of new FormData(event.currentTarget)) {
      settings[name] = Number(value);
    }

    setError("");
    createDataset(run.id, { ...settings, backgrounds } as DatasetConfig).then(onGenerate, fail);
  }

  function recolour(index: number, colour: string) {
    setBackgrounds(backgrounds.map((old, i) => (i === index ? colour : old)));
  }

  if (dataset === undefined) return error ? <p className="error" role="alert">{error}</p> : null;

  return (
    <div className="split">
      <form className="settings" onSubmit={generate}>
        {ROWS.map(([label, ...names]) => (
          <label key={label}>
            {label}
            <span>
              {names.map((name) => (
                <input
                  key={name}
                  name={name}
                  type="number"
                  step="any"
                  defaultValue={saved[name]}
                  required
                />
              ))}
            </span>
          </label>
        ))}
        <label>
          Backgrounds
          <span>
            {backgrounds.length === 0 && <span className="muted">Random colours</span>}
            {backgrounds.map((colour, i) => (
              <input
                key={i}
                type="color"
                value={colour}
                onChange={(event) => recolour(i, event.target.value)}
              />
            ))}
          </span>
        </label>
        <p>
          <button type="button" onClick={() => setBackgrounds([...backgrounds, "#ffffff"])}>
            Add colour
          </button>
          {backgrounds.length > 0 && (
            <button type="button" onClick={() => setBackgrounds([])}>Use random colours</button>
          )}
        </p>
        {error && <p className="error" role="alert">{error}</p>}
        <button className="primary">Generate dataset</button>
      </form>
      <SplatViewer object={run.model_url!} />
    </div>
  );
}
