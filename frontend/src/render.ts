import * as SPLAT from "gsplat";

import type { PlannedView } from "./types";

interface RenderedView {
  view: PlannedView;
  image: Blob; // the object over its background, JPEG
  mask: Blob; // white where the object is, PNG
}

// Each view is drawn at this multiple of its size and scaled down, which smooths edges and detail.
const SUPERSAMPLING = 2;

// The sorter stays silent when the view barely changed, so waiting for it gives up after this long.
const SORT_PATIENCE_MS = 1500;

/** A splat model read from a .ply file, one array per property. */
interface Model {
  count: number;
  column: (name: string) => Float32Array;
  /** View-dependent terms per colour channel: 15 for a full model, 0 for flat colour only. */
  shadingTerms: number;
  splat: SPLAT.Splat;
}

async function loadModel(url: string): Promise<Model> {
  const response = await fetch(url);
  if (!response.ok) throw new Error("The object model could not be loaded.");

  const file = await response.arrayBuffer();
  const header = new TextDecoder().decode(file.slice(0, 16384));
  const headerEnd = header.indexOf("end_header\n") + "end_header\n".length;
  const names = header
    .slice(0, headerEnd)
    .split("\n")
    .filter((line) => line.startsWith("property float "))
    .map((line) => line.split(" ")[2]);

  const table = new Float32Array(file.slice(headerEnd));
  const count = table.length / names.length;

  const column = (name: string) => {
    const at = names.indexOf(name);
    const values = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      values[i] = table[i * names.length + at];
    }
    return values;
  };

  const interleave = (columns: string[], convert = (value: number) => value) => {
    const arrays = columns.map(column);
    const values = new Float32Array(count * columns.length);
    for (let i = 0; i < count; i++) {
      for (let c = 0; c < columns.length; c++) {
        values[i * columns.length + c] = convert(arrays[c][i]);
      }
    }
    return values;
  };

  // The library's own loader keeps only 8 bits of each rotation, so the model is built here.
  const colours = new Uint8Array(count * 4);
  const opacity = column("opacity");
  for (let i = 0; i < count; i++) {
    colours[4 * i + 3] = 255 / (1 + Math.exp(-opacity[i])); // stored as a logit
  }

  const data = new SPLAT.SplatData(
    count,
    interleave(["x", "y", "z"]),
    interleave(["rot_0", "rot_1", "rot_2", "rot_3"]),
    interleave(["scale_0", "scale_1", "scale_2"], Math.exp),
    colours,
  );

  const shadingTerms = names.filter((name) => name.startsWith("f_rest_")).length / 3;
  return { count, column, shadingTerms, splat: new SPLAT.Splat(data) };
}

/**
 * The 16 spherical harmonics of degree 0 to 3 for a unit direction. These are the standard
 * formulas, in the order and sign Gaussian Splatting models use.
 */
function harmonics(x: number, y: number, z: number): number[] {
  const xx = x * x;
  const yy = y * y;
  const zz = z * z;

  return [
    // Degree 0
    0.28209479177387814,

    // Degree 1
    -0.4886025119029199 * y,
    0.4886025119029199 * z,
    -0.4886025119029199 * x,

    // Degree 2
    1.0925484305920792 * (x * y),
    -1.0925484305920792 * (y * z),
    0.31539156525252005 * (2 * zz - xx - yy),
    -1.0925484305920792 * (x * z),
    0.5462742152960396 * (xx - yy),

    // Degree 3
    -0.5900435899266435 * y * (3 * xx - yy),
    2.890611442640554 * (x * y) * z,
    -0.4570457994644658 * y * (4 * zz - xx - yy),
    0.3731763325901154 * z * (2 * zz - 3 * xx - 3 * yy),
    -0.4570457994644658 * x * (4 * zz - xx - yy),
    1.445305721320277 * z * (xx - yy),
    -0.5900435899266435 * x * (xx - 3 * yy),
  ];
}

/** Returns a function that recolours the model for a camera position. */
function colouring(model: Model): (eye: [number, number, number]) => void {
  const x = model.column("x");
  const y = model.column("y");
  const z = model.column("z");

  // Per colour channel: the flat term, then the view-dependent terms.
  const terms: Float32Array[][] = [];
  for (let channel = 0; channel < 3; channel++) {
    const columns = [model.column(`f_dc_${channel}`)];
    for (let k = 0; k < model.shadingTerms; k++) {
      columns.push(model.column(`f_rest_${channel * model.shadingTerms + k}`));
    }
    terms.push(columns);
  }

  return (eye) => {
    const colours = model.splat.data.colors;

    for (let i = 0; i < model.count; i++) {
      const dx = x[i] - eye[0];
      const dy = y[i] - eye[1];
      const dz = z[i] - eye[2];
      const length = Math.hypot(dx, dy, dz);
      const basis = harmonics(dx / length, dy / length, dz / length);

      for (let channel = 0; channel < 3; channel++) {
        let colour = 0.5;
        for (let k = 0; k < terms[channel].length; k++) {
          colour += terms[channel][k][i] * basis[k];
        }
        colours[4 * i + channel] = Math.max(0, Math.min(1, colour)) * 255;
      }
    }

    model.splat.data.changed = true;
  };
}

/** Resolves once `ready()` holds, checking between the browser's other tasks. */
function until(ready: () => boolean): Promise<void> {
  return new Promise((resolve) => {
    const check = () => {
      if (ready()) resolve();
      else setTimeout(check, 2);
    };
    check();
  });
}

/** Resolves when the renderer has finished depth-sorting the splats for the current camera. */
function sorted(renderer: SPLAT.WebGLRenderer): Promise<void> {
  const worker = renderer.renderProgram.worker!;
  return new Promise((resolve) => {
    const finish = () => {
      worker.removeEventListener("message", onMessage);
      clearTimeout(timeout);
      resolve();
    };
    const onMessage = (message: MessageEvent) => {
      if (message.data.depthIndex) finish();
    };
    const timeout = setTimeout(finish, SORT_PATIENCE_MS);
    worker.addEventListener("message", onMessage);
  });
}

const toBlob = (canvas: HTMLCanvasElement, type: string) =>
  new Promise<Blob>((resolve) => canvas.toBlob((blob) => resolve(blob!), type, 0.95));

function canvasOf(width: number, height: number) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return { canvas, context: canvas.getContext("2d", { willReadFrequently: true })! };
}

/** The object cut out of its render, and its mask. Faint wisps beyond it become a soft edge. */
function cutOut(view: PlannedView, frame: ImageBitmap) {
  const { width, height } = view;
  const object = canvasOf(width, height);
  const mask = canvasOf(width, height);
  const matte = canvasOf(width, height);

  object.context.imageSmoothingQuality = "high";
  object.context.drawImage(frame, 0, 0, width, height);

  // The matte is white wherever the object is at least half opaque.
  const pixels = object.context.getImageData(0, 0, width, height);
  for (let i = 0; i < pixels.data.length; i += 4) {
    const value = pixels.data[i + 3] > 127 ? 255 : 0;
    pixels.data.set([value, value, value, value], i);
  }
  matte.context.putImageData(pixels, 0, 0);

  // Blurred and doubled, the matte is solid over the object and fades out within a few pixels.
  mask.context.filter = "blur(1.5px)";
  mask.context.drawImage(matte.canvas, 0, 0);
  mask.context.filter = "none";
  mask.context.globalCompositeOperation = "lighter";
  mask.context.drawImage(mask.canvas, 0, 0);

  object.context.globalCompositeOperation = "destination-in";
  object.context.drawImage(mask.canvas, 0, 0);

  // The uploaded mask is plain black and white.
  mask.context.globalCompositeOperation = "source-over";
  mask.context.fillStyle = "black";
  mask.context.fillRect(0, 0, width, height);
  mask.context.drawImage(matte.canvas, 0, 0);

  return { object: object.canvas, mask: mask.canvas };
}

/**
 * Render planned views of the model at `modelUrl`, one at a time, off screen.
 * The model is rendered alone on a transparent canvas, so its alpha channel is the object mask.
 */
export async function* renderViews(
  modelUrl: string,
  views: PlannedView[],
): AsyncGenerator<RenderedView> {
  const model = await loadModel(modelUrl);
  const colourFrom = colouring(model);
  const scene = new SPLAT.Scene();
  const camera = new SPLAT.Camera();

  // No render passes: the library's default fade-in would leave the captured frames half drawn.
  const renderer = new SPLAT.WebGLRenderer(document.createElement("canvas"), []);

  try {
    scene.addObject(model.splat);

    for (const view of views) {
      // The library reads the focal length on its first frame only. A plan's views share one.
      renderer.setSize(view.width * SUPERSAMPLING, view.height * SUPERSAMPLING);
      camera.data.fx = camera.data.fy = view.focal_pixels * SUPERSAMPLING;
      camera.position = new SPLAT.Vector3(...view.position);
      const [w, x, y, z] = view.rotation_wxyz;
      camera.rotation = new SPLAT.Quaternion(x, y, z, w);

      colourFrom(view.position);
      // Before the first frame there is nothing to mark: that frame takes the whole model.
      renderer.renderProgram.renderData?.markDirty(model.splat);

      // Three frames per view. The first hands the model (or just its new colours) to the
      // renderer, which prepares it in the background. The second asks for a depth sort from
      // here, and the third draws.
      renderer.render(scene, camera);
      await until(() => renderer.renderProgram.renderData!.dataChanged);
      renderer.render(scene, camera);
      await sorted(renderer);
      renderer.render(scene, camera);

      // Snapshot the frame now: the WebGL drawing buffer may be cleared once this task ends.
      const frame = await createImageBitmap(renderer.canvas);
      const cut = cutOut(view, frame);
      frame.close();

      // Brightness belongs to the object only: the background keeps exactly the planned colour.
      const { canvas, context } = canvasOf(view.width, view.height);
      context.fillStyle = view.background;
      context.fillRect(0, 0, view.width, view.height);
      context.filter = `brightness(${view.brightness})`;
      context.drawImage(cut.object, 0, 0);

      const image = await toBlob(canvas, "image/jpeg");
      const mask = await toBlob(cut.mask, "image/png");
      yield { view, image, mask };
    }
  } finally {
    renderer.dispose();
  }
}
