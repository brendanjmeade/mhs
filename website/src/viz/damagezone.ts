// The damage-zone page: a rough master fault and its fractal population under
// a rising load, the stress shells of the final state around them, in
// Babylon.js.
//
// WHY A SECOND ENGINE. Every other scene on this site is three.js through
// stage.ts, rendered on demand. This page is the one that MOVES -- the load
// ramps, elements light as they first fail, the big events flash their
// footprints -- and it stacks translucent nested shells with a clip plane
// through them, which is a continuous-render, sorted-transparency scene.
// Babylon's PBR materials, glTF loader and clip planes do that out of the box,
// and the page is deliberately self-contained: it shares the data layout
// (dz_manifest.json, float32 .bin arrays, glTF shells in km with z up) and
// nothing else, so neither viewer can break the other.
//
// COORDINATES ARE THE MODEL'S OWN. The scene is right-handed with +z up
// (`useRightHandedSystem`, `camera.upVector`), so the arrays and the glTF
// files are used exactly as the study wrote them: kilometres, depth negative,
// no transform node, the same numbers as the manifest.
//
// COLOUR IS DATA ON THE FAULTS AND MATERIAL ON THE SHELLS. A fault element
// carries one value (its first-failure load, how often it failed, its slip)
// and is painted by a colour map with its scale in the legend; a level set
// carries one value everywhere by definition, so the shells are coloured by
// rung and read by silhouette and light.

import { Engine } from "@babylonjs/core/Engines/engine";
import { Scene } from "@babylonjs/core/scene";
import { ArcRotateCamera } from "@babylonjs/core/Cameras/arcRotateCamera";
import { Vector3 } from "@babylonjs/core/Maths/math.vector";
import { Color3, Color4 } from "@babylonjs/core/Maths/math.color";
import { Plane } from "@babylonjs/core/Maths/math.plane";
import { HemisphericLight } from "@babylonjs/core/Lights/hemisphericLight";
import { DirectionalLight } from "@babylonjs/core/Lights/directionalLight";
import { Mesh } from "@babylonjs/core/Meshes/mesh";
import { VertexData } from "@babylonjs/core/Meshes/mesh.vertexData";
import { VertexBuffer } from "@babylonjs/core/Buffers/buffer";
import { CreateLines } from "@babylonjs/core/Meshes/Builders/linesBuilder";
import type { LinesMesh } from "@babylonjs/core/Meshes/linesMesh";
import { PBRMaterial } from "@babylonjs/core/Materials/PBR/pbrMaterial";
import { Material } from "@babylonjs/core/Materials/material";
import { SceneLoader } from "@babylonjs/core/Loading/sceneLoader";
import { AbstractMesh } from "@babylonjs/core/Meshes/abstractMesh";
import { RawCubeTexture } from "@babylonjs/core/Materials/Textures/rawCubeTexture";
import { Constants } from "@babylonjs/core/Engines/constants";
import { DefaultRenderingPipeline } from "@babylonjs/core/PostProcesses/RenderPipeline/Pipelines/defaultRenderingPipeline";
import "@babylonjs/core/Materials/Textures/Loaders/envTextureLoader";
import "@babylonjs/loaders/glTF/2.0";

// ---------------------------------------------------------------- payload --
interface ArrayRec { file: string; dtype: string; shape: number[]; bytes: number }
interface Surface {
  scene: string; kernel: string; scalar: string; ladder?: string; level_tag: string; rung: number; rungs?: number;
  load?: number;   // lam / lam0 of the state contoured, for a scene sampled per load
  level_GPa: number; level_MPa: number; file: string; triangles: number;
  area_km2: number; pieces: number;
  distance_to_other_kernel_km?: { median: number; max: number };
}
interface KernelStats {
  lam0: number; lam_end: number; n_events: number; max_size: number; alpha: number;
  B_master: number; B_population: number; mineig: number; master_ever: number;
  population_ever: number; population_faults_ever: number;
  n_early_population: number; total_moment_Nm: number; population_moment_Nm: number;
  max_event_moment_Nm: number; runaway: boolean;
}
export interface Manifest {
  schema: number; arrays: Record<string, ArrayRec>; kernels: Record<string, KernelStats>;
  n_elements: number; n_master: number; n_faults: number; h_km: number; eps_km: number;
  big_event: number; riedel: { name: string; offset_deg: number; share: number }[];
  trace: number[][]; box: { lo: number[]; hi: number[] };
  surfaces?: Surface[];
  scenes?: Record<string, { grid: { dims: number[]; spacing: number }; spacing_over_eps: number;
                            band_eps: number; band_share: number; centre: number[] | null;
                            loads?: number[] }>;
  master: Record<string, number | string>; sense: { dextral: boolean; master_rake_deg: number };
}

const DTYPES: Record<string, any> = {
  float32: Float32Array, int32: Int32Array, uint32: Uint32Array,
  uint16: Uint16Array, int8: Int8Array, uint8: Uint8Array,
};

export class Payload {
  manifest!: Manifest;
  private cache = new Map<string, any>();
  constructor(readonly base: string) {}
  async load() {
    this.manifest = await (await fetch(this.base + "dz_manifest.json")).json();
  }
  async array<T = Float32Array>(name: string): Promise<T> {
    const hit = this.cache.get(name);
    if (hit) return hit;
    const rec = this.manifest.arrays[name];
    if (!rec) throw new Error(`no array ${name}`);
    const r = await fetch(this.base + rec.file);
    if (!r.ok) throw new Error(`${rec.file}: ${r.status}`);
    const buf = await r.arrayBuffer();
    if (buf.byteLength !== rec.bytes) throw new Error(`${rec.file}: ${buf.byteLength} of ${rec.bytes} bytes`);
    const a = new DTYPES[rec.dtype](buf);
    this.cache.set(name, a);
    return a;
  }
}

// --------------------------------------------------------------- colours --
/** viridis, sampled at 9 stops (the site's colormaps.ts carries the 256-entry
 * table for three.js shaders; here the stops are interpolated on the CPU
 * because a fault's colours are rewritten per frame of the animation). */
const VIRIDIS = [
  [0.267, 0.005, 0.329], [0.283, 0.141, 0.458], [0.254, 0.265, 0.530],
  [0.207, 0.372, 0.553], [0.164, 0.471, 0.558], [0.128, 0.567, 0.551],
  [0.135, 0.659, 0.518], [0.267, 0.749, 0.441], [0.478, 0.821, 0.318],
  [0.741, 0.873, 0.150], [0.993, 0.906, 0.144],
];
const MAGMA = [
  [0.001, 0.000, 0.014], [0.088, 0.058, 0.226], [0.254, 0.063, 0.434],
  [0.420, 0.108, 0.506], [0.584, 0.158, 0.493], [0.740, 0.213, 0.435],
  [0.878, 0.310, 0.350], [0.966, 0.457, 0.286], [0.995, 0.628, 0.314],
  [0.995, 0.800, 0.453], [0.987, 0.991, 0.750],
];
function ramp(table: number[][], t: number, out: Float32Array, k: number) {
  const x = Math.min(Math.max(t, 0), 1) * (table.length - 1);
  const i = Math.min(Math.floor(x), table.length - 2);
  const f = x - i;
  for (let c = 0; c < 3; c++) out[k + c] = table[i][c] * (1 - f) + table[i + 1][c] * f;
  out[k + 3] = 1;
}
function cssRamp(table: number[][]): string {
  return `linear-gradient(to right, ${table.map((c) =>
    `rgb(${c.map((v) => Math.round(v * 255)).join(",")})`).join(",")})`;
}

// ----------------------------------------------------------- environment --
/** A small cube map painted in code: sky above, floor below, two softboxes.
 *  Not prefiltered, so rough surfaces see it only approximately; the glossy
 *  shells are the point and they see it sharp. */
function studioEnvironment(scene: Scene, size = 128): RawCubeTexture {
  const faces: Uint8Array[] = [];
  // Babylon's face order: +x, -x, +y, -y, +z, -z (the scene is z up, so +z is the sky)
  for (let face = 0; face < 6; face++) {
    const px = new Uint8Array(size * size * 4);
    for (let j = 0; j < size; j++) {
      for (let i = 0; i < size; i++) {
        const u = (i + 0.5) / size * 2 - 1, v = (j + 0.5) / size * 2 - 1;
        // the direction this texel looks along
        let d: [number, number, number];
        switch (face) {
          case 0: d = [1, -v, -u]; break;
          case 1: d = [-1, -v, u]; break;
          case 2: d = [u, 1, v]; break;
          case 3: d = [u, -1, -v]; break;
          case 4: d = [u, -v, 1]; break;
          default: d = [-u, -v, -1];
        }
        const n = Math.hypot(d[0], d[1], d[2]);
        const z = d[2] / n, x = d[0] / n, y = d[1] / n;
        // A light studio: a pale floor (the camera looks down, so most of
        // what a surface reflects is the floor) under a brighter sky, a
        // horizon line, and panels with crisp edges all round, because hard
        // edges in the environment are what a polished surface shows.
        const t = (z + 1) / 2;
        let r = 0.34 + 0.36 * t, g = 0.36 + 0.38 * t, b = 0.40 + 0.42 * t;
        const horizon = Math.max(0, 1 - Math.abs(z) / 0.035) * 0.8;
        r += horizon * 0.95; g += horizon * 0.97; b += horizon * 1.0;
        const box = (cx: number, cy: number, cz: number, w: number, k: number) => {
          const n_ = Math.hypot(cx, cy, cz);
          const dot = (x * cx + y * cy + z * cz) / n_;
          return dot > w ? k * Math.min(1, (dot - w) / (1 - w) * 10) : 0;
        };
        const warm = box(-0.45, 0.6, 0.66, 0.955, 2.0);    // the key, high to -x +y
        const cool = box(0.7, -0.5, 0.2, 0.965, 1.2);      // the fill, low to +x -y
        const top = box(0, 0, 1, 0.93, 1.0);               // straight overhead
        const ring = box(0, 1, 0.4, 0.975, 0.9) + box(0, -1, 0.4, 0.975, 0.9)
                   + box(1, 0, 0.5, 0.975, 0.9) + box(-1, 0.2, 0.3, 0.975, 0.9);
        r += warm * 1.0 + cool * 0.72 + top * 0.95 + ring * 0.96;
        g += warm * 0.94 + cool * 0.84 + top * 0.97 + ring * 0.97;
        b += warm * 0.82 + cool * 1.0 + top * 1.0 + ring * 1.0;
        const o = 4 * (j * size + i);
        px[o] = Math.min(255, r * 255); px[o + 1] = Math.min(255, g * 255);
        px[o + 2] = Math.min(255, b * 255); px[o + 3] = 255;
      }
    }
    faces.push(px);
  }
  const tex = new RawCubeTexture(scene, faces, size, Constants.TEXTUREFORMAT_RGBA,
                                 Constants.TEXTURETYPE_UNSIGNED_INT, true);
  tex.gammaSpace = true;
  return tex;
}

// ---------------------------------------------------------------- scene --
export type Paint = "first" | "count" | "slip";
export type View = "oblique" | "strike" | "cross" | "top";
const PAINT_LABEL: Record<Paint, string> = {
  first: "load at first failure, λ/λ₀", count: "failures per element",
  slip: "cumulative slip (m)",
};
const RUNG_COLOURS = [[0.12, 0.36, 1.00], [0.10, 0.80, 1.00], [0.45, 1.00, 0.70], [1.00, 0.88, 0.18], [1.00, 0.36, 0.08]];
const MAX_RUNGS = 5;
/** A shell's rung as a fraction of its ladder, 0 the outermost, 1 the innermost. */
const rungFrac = (s: Surface) => { const n = s.rungs ?? 4; return n > 1 ? s.rung / (n - 1) : 1; };
const LOBE_COLOURS: Record<string, number[]> = { "+": [1.00, 0.42, 0.10], "-": [0.18, 0.50, 1.00] };
const UNSLIPPED = [0.16, 0.17, 0.20];
const LOCKED = [0.30, 0.31, 0.34];

export class DzScene {
  readonly engine: Engine;
  readonly scene: Scene;
  readonly camera: ArcRotateCamera;
  private master!: Mesh;
  private population!: Mesh;
  private colours: Float32Array[] = [];      // per mesh, 4 per vertex
  private shells: AbstractMesh[] = [];
  private shellRoots = new Map<string, AbstractMesh[]>();
  private pipe!: DefaultRenderingPipeline;
  private trace!: LinesMesh;
  light = false;   // the plate: dark (default) or white
  private box: { lo: number[]; hi: number[] };
  private n = 0;
  private nm = 0;
  constructor(readonly canvas: HTMLCanvasElement, readonly man: Manifest) {
    this.engine = new Engine(canvas, true, { preserveDrawingBuffer: true, stencil: true }, true);
    this.scene = new Scene(this.engine);
    this.scene.useRightHandedSystem = true;
    // A synthetic studio for the PBR materials: a bright sky, a dark floor and
    // two softboxes, so glossy surfaces have something to reflect. Built in
    // code so the page ships no environment file.
    this.scene.environmentTexture = studioEnvironment(this.scene);
    this.box = man.box;
    const c = this.centre();
    this.camera = new ArcRotateCamera("cam", -1.0, 1.1, 30, c, this.scene);
    this.camera.upVector = new Vector3(0, 0, 1);
    this.camera.lowerRadiusLimit = 0.3;
    this.camera.upperRadiusLimit = 200;
    this.camera.wheelDeltaPercentage = 0.02;
    this.camera.minZ = 0.05;
    this.camera.maxZ = 500;
    this.camera.attachControl(canvas, true);
    const hemi = new HemisphericLight("hemi", new Vector3(0.2, -0.3, 1), this.scene);
    hemi.intensity = 0.6;
    hemi.groundColor = new Color3(0.10, 0.11, 0.14);
    const key = new DirectionalLight("key", new Vector3(-0.6, 1.0, -1.2), this.scene);
    key.intensity = 2.2;
    key.diffuse = new Color3(1.0, 0.96, 0.90);
    key.specular = new Color3(1.0, 0.98, 0.95);
    const fill = new DirectionalLight("fill", new Vector3(1.0, -0.5, -0.3), this.scene);
    fill.intensity = 0.8;
    fill.diffuse = new Color3(0.82, 0.90, 1.0);
    // anti-aliasing, a touch of sharpening and bloom, filmic tone mapping
    const pipe = this.pipe = new DefaultRenderingPipeline("look", true, this.scene, [this.camera]);
    pipe.fxaaEnabled = true;
    pipe.sharpenEnabled = true;
    pipe.sharpen.edgeAmount = 0.25;
    pipe.bloomEnabled = true;
    pipe.bloomKernel = 64;
    pipe.bloomScale = 0.5;
    pipe.imageProcessingEnabled = true;
    pipe.imageProcessing.toneMappingEnabled = true;
    pipe.imageProcessing.toneMappingType = 1;   // ACES
    this.setLook(false);
    this.engine.runRenderLoop(() => this.scene.render());
    addEventListener("resize", () => this.engine.resize());
  }

  centre(): Vector3 {
    const { lo, hi } = this.box;
    return new Vector3((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
  }

  // --- the faults ----------------------------------------------------------
  build(tris: Float32Array, faultId: Int32Array, nMaster: number) {
    this.n = tris.length / 9;
    this.nm = nMaster;
    const parts: [string, number, number][] = [["master", 0, nMaster], ["population", nMaster, this.n]];
    const made: Mesh[] = [];
    for (const [name, e0, e1] of parts) {
      const m = e1 - e0;
      const pos = new Float32Array(m * 9);
      const nrm = new Float32Array(m * 9);
      const idx = new Uint32Array(m * 3);
      pos.set(tris.subarray(e0 * 9, e1 * 9));
      for (let e = 0; e < m; e++) {
        const o = e * 9;
        const ax = pos[o + 3] - pos[o], ay = pos[o + 4] - pos[o + 1], az = pos[o + 5] - pos[o + 2];
        const bx = pos[o + 6] - pos[o], by = pos[o + 7] - pos[o + 1], bz = pos[o + 8] - pos[o + 2];
        let nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
        const l = Math.hypot(nx, ny, nz) || 1;
        nx /= l; ny /= l; nz /= l;
        for (let v = 0; v < 3; v++) { nrm[o + 3 * v] = nx; nrm[o + 3 * v + 1] = ny; nrm[o + 3 * v + 2] = nz; }
        idx[3 * e] = 3 * e; idx[3 * e + 1] = 3 * e + 1; idx[3 * e + 2] = 3 * e + 2;
      }
      const col = new Float32Array(m * 12).fill(1);
      const mesh = new Mesh(name, this.scene);
      const vd = new VertexData();
      vd.positions = pos; vd.normals = nrm; vd.indices = idx; vd.colors = col;
      vd.applyToMesh(mesh, true);
      const mat = new PBRMaterial(name + "_mat", this.scene);
      mat.metallic = 0.0; mat.roughness = 0.32;
      mat.backFaceCulling = false;
      mat.twoSidedLighting = true;
      mat.albedoColor = new Color3(1, 1, 1);
      mat.specularIntensity = 0.7;
      mat.environmentIntensity = 0.6;    // the paint must stay legible
      mesh.material = mat;
      mesh.useVertexColors = true;
      made.push(mesh);
      this.colours.push(col);
    }
    [this.master, this.population] = made;
    // the free surface and the trace
    // the free surface is marked by the trace alone: a sheet, however faint,
    // greys the whole plate once the image is tone-mapped
    const trace = CreateLines("trace", {
      points: this.man.trace.map(([x, y]) => new Vector3(x, y, 0.002)),
    }, this.scene);
    trace.color = new Color3(1, 1, 1);
    trace.alpha = 0.9;
    this.trace = trace;
    this.setLook(this.light);
    this.view("oblique");
  }

  /** Paint every element from a per-element value in [0, 1] (negative =
   * never slipped, NaN = locked by orientation), master and population from
   * the same ramp. */
  paint(t: Float32Array, table: number[][] = VIRIDIS) {
    const meshes = [this.master, this.population];
    const starts = [0, this.nm];
    for (let p = 0; p < 2; p++) {
      const col = this.colours[p];
      const m = col.length / 12;
      for (let e = 0; e < m; e++) {
        const v = t[starts[p] + e];
        const o = e * 12;
        if (Number.isNaN(v)) {
          for (let k = 0; k < 3; k++) { col[o + 4 * k] = LOCKED[0]; col[o + 4 * k + 1] = LOCKED[1]; col[o + 4 * k + 2] = LOCKED[2]; col[o + 4 * k + 3] = 1; }
        } else if (v < 0) {
          for (let k = 0; k < 3; k++) { col[o + 4 * k] = UNSLIPPED[0]; col[o + 4 * k + 1] = UNSLIPPED[1]; col[o + 4 * k + 2] = UNSLIPPED[2]; col[o + 4 * k + 3] = 1; }
        } else {
          ramp(table, v, col, o);
          for (let k = 1; k < 3; k++) { col[o + 4 * k] = col[o]; col[o + 4 * k + 1] = col[o + 1]; col[o + 4 * k + 2] = col[o + 2]; col[o + 4 * k + 3] = 1; }
        }
      }
      meshes[p].updateVerticesData(VertexBuffer.ColorKind, col);
    }
  }

  /** Flash the elements of one footprint white on top of the current paint. */
  flash(elements: Uint16Array | number[], amount: number) {
    const meshes = [this.master, this.population];
    const starts = [0, this.nm];
    for (const e of elements) {
      const p = e < this.nm ? 0 : 1;
      const col = this.colours[p];
      const o = (e - starts[p]) * 12;
      for (let k = 0; k < 3; k++) {
        for (let c = 0; c < 3; c++) col[o + 4 * k + c] = col[o + 4 * k + c] * (1 - amount) + amount;
      }
    }
    for (let p = 0; p < 2; p++) meshes[p].updateVerticesData(VertexBuffer.ColorKind, this.colours[p]);
  }

  setFaults(master: boolean, population: boolean) {
    this.master.setEnabled(master);
    this.population.setEnabled(population);
  }

  // --- the shells ----------------------------------------------------------
  private async loadShell(base: string, s: Surface): Promise<AbstractMesh[]> {
    const hit = this.shellRoots.get(s.file);
    if (hit) return hit;
    const r = await SceneLoader.ImportMeshAsync("", base, s.file, this.scene);
    const meshes = r.meshes.filter((m) => m.getTotalVertices() > 0);
    const f = rungFrac(s);
    const colour = s.scalar === "dcfs" ? LOBE_COLOURS[s.level_tag[0]]
      : RUNG_COLOURS[Math.round(f * (RUNG_COLOURS.length - 1))];
    for (const m of meshes) {
      // glass: a tinted, nearly transparent body under a polished, reflective
      // skin. Specular and reflections stay opaque over the alpha (Babylon's
      // default), which is what reads as glass; the clear coat adds the
      // sharp highlight of the key light.
      const mat = new PBRMaterial(s.file + "_mat", this.scene);
      mat.metadata = { colour, f, lobe: s.scalar === "dcfs" };
      mat.metallic = 0.0;
      mat.roughness = 0.05;
      mat.specularIntensity = 1.0;
      mat.clearCoat.isEnabled = true;
      mat.clearCoat.intensity = 1.0;
      mat.clearCoat.roughness = 0.02;
      mat.clearCoat.indexOfRefraction = 1.6;
      mat.transparencyMode = Material.MATERIAL_ALPHABLEND;
      this.dressShell(mat);
      mat.backFaceCulling = false;
      mat.twoSidedLighting = true;
      mat.needDepthPrePass = true;
      m.material = mat;
      m.isPickable = false;
      m.setEnabled(false);
    }
    // the loader's empty __root__ stays enabled: a disabled ancestor hides
    // every shell under it, whatever the shells' own state
    this.shellRoots.set(s.file, meshes);
    return meshes;
  }

  /** Colour, glow and transparency of one shell under the current look. */
  private dressShell(mat: PBRMaterial) {
    const { colour, f, lobe } = mat.metadata as { colour: number[]; f: number; lobe: boolean };
    if (this.light) {
      // on white the glass is a tinted body, darker and denser, with the
      // studio's highlights for the gloss and almost no glow of its own
      const k = 0.62;
      mat.albedoColor = new Color3(colour[0] * k, colour[1] * k, colour[2] * k);
      mat.emissiveColor = new Color3(colour[0] * 0.04, colour[1] * 0.04, colour[2] * 0.04);
      mat.environmentIntensity = 0.7;
      mat.alpha = lobe ? 0.5 + 0.3 * f : 0.45 + 0.4 * f;
    } else {
      // self-lit: the colour glows through the glass and the bloom picks it up
      mat.albedoColor = new Color3(colour[0], colour[1], colour[2]);
      mat.emissiveColor = new Color3(colour[0] * 0.38, colour[1] * 0.38, colour[2] * 0.38);
      mat.environmentIntensity = 1.0;
      mat.alpha = lobe ? 0.35 + 0.3 * f : 0.28 + 0.42 * f;
    }
  }

  /** The plate: a dark one that glows, or a white one that is printed. */
  setLook(light: boolean) {
    this.light = light;
    const ip = this.pipe.imageProcessing;
    if (light) {
      // no tone curve on the white plate: ACES would turn the paper grey
      this.scene.clearColor = new Color4(0.985, 0.985, 0.98, 1);
      this.pipe.bloomEnabled = false;
      ip.toneMappingEnabled = false;
      ip.exposure = 1.0; ip.contrast = 1.05;
      this.scene.environmentIntensity = 0.7;
    } else {
      // the clear colour is tone-mapped with everything else, so it is set dark
      this.scene.clearColor = new Color4(0.028, 0.032, 0.046, 1);
      this.pipe.bloomEnabled = true;
      this.pipe.bloomThreshold = 0.55;
      this.pipe.bloomWeight = 0.35;
      ip.toneMappingEnabled = true;
      ip.exposure = 1.5; ip.contrast = 1.25;
      this.scene.environmentIntensity = 1.1;
    }
    if (this.trace) { this.trace.color = light ? new Color3(0.1, 0.1, 0.12) : new Color3(1, 1, 1); }
    for (const [, meshes] of this.shellRoots)
      for (const m of meshes) if (m.material instanceof PBRMaterial) this.dressShell(m.material);
  }

  /** Fetch shells into the cache without showing them: the other loads of a
   *  scene sampled per load, so the animation steps without a stall. */
  async prefetch(base: string, surfaces: Surface[]) {
    for (const s of surfaces) await this.loadShell(base, s);
  }

  private seq = 0;
  async showShells(base: string, want: Surface[]): Promise<boolean> {
    const mine = ++this.seq;
    const groups = await Promise.all(want.map((s) => this.loadShell(base, s)));
    if (mine !== this.seq) return false;
    for (const m of this.shells) m.setEnabled(false);
    this.shells = groups.flat();
    for (const m of this.shells) m.setEnabled(true);
    return true;
  }

  // --- the cut, the view, the picture -------------------------------------
  setCut(x: number | null) {
    this.scene.clipPlane = x === null ? null : new Plane(1, 0, 0, -x);
  }

  view(name: View) {
    const c = this.centre();
    const { lo, hi } = this.box;
    const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    const r = span * 1.35;
    // alpha is the azimuth in the (x, y) plane from +x, beta the polar angle
    // from the up vector; the master strikes along y and dips toward +x
    const want: Record<View, [number, number]> = {
      oblique: [-0.95, 1.05], strike: [-Math.PI / 2, 1.25], cross: [0.0, 1.35], top: [-Math.PI / 2, 0.02],
    };
    const [a, b] = want[name];
    this.camera.target = c;
    this.camera.alpha = a; this.camera.beta = b; this.camera.radius = r;
  }

  /** Look at a point from the current direction, at a given distance. */
  focus(c: number[], radius: number) {
    this.camera.target = new Vector3(c[0], c[1], c[2]);
    this.camera.radius = radius;
  }

  screenshot(): string {
    this.scene.render();
    return this.canvas.toDataURL("image/png");
  }
}

// ----------------------------------------------------------------- page --
export async function startDz(root: HTMLElement, baseUrl: string) {
  const canvasEl = root.querySelector<HTMLElement>("[data-canvas]")!;
  const status = root.querySelector<HTMLElement>("[data-status]")!;
  const legend = root.querySelector<HTMLElement>("[data-legend]")!;
  const base = baseUrl.replace(/\/?$/, "/") + "data/dz/";
  const p = new Payload(base);
  try {
    await p.load();
  } catch (e) {
    status.textContent = `Could not load the manifest: ${e}`;
    return;
  }
  const man = p.manifest;
  const canvas = document.createElement("canvas");
  canvas.style.width = "100%";
  canvas.style.height = "100%";
  canvasEl.appendChild(canvas);
  const view = new DzScene(canvas, man);
  (root as HTMLElement & { dz?: DzScene }).dz = view;   // for tooling: the live scene
  const [tris, faultId] = await Promise.all([p.array("tris"), p.array<Int32Array>("fault_id")]);
  view.build(tris, faultId, man.n_master);
  view.engine.resize();

  const kernels = Object.keys(man.kernels);
  // The initial state can be set from the query string, so a view is a link:
  // ?kernel=classical&paint=slip&load=1.5&shells=envelope&scalar=dcfs
  //  &shellkernel=classical&ladder=log&rungs=2&cut=1.2&faults=master&view=strike&look=light
  const q = new URLSearchParams(location.search);
  const pick = <T extends string>(key: string, allowed: readonly T[], dflt: T): T => {
    const v = q.get(key);
    return v !== null && (allowed as readonly string[]).includes(v) ? (v as T) : dflt;
  };
  const num = (key: string, dflt: number, lo: number, hi: number): number => {
    const v = Number(q.get(key));
    return q.has(key) && Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : dflt;
  };
  const sceneNames = Object.keys(man.scenes ?? {});
  let kernel = pick("kernel", kernels, kernels.includes("mollified") ? "mollified" : kernels[0]);
  let paint: Paint = pick("paint", ["first", "count", "slip"] as const, "first");
  let lam = num("load", 2.0, 1.0, 2.0);  // the load shown, in lam0
  let playing = false;
  let shellScene = pick("shells", ["none", ...sceneNames], "none");
  let shellScalar = pick("scalar", ["von_mises", "dcfs"] as const, "von_mises");
  let ladder = pick("ladder", ["pct", "log"] as const, "pct");
  let shellKernel = pick("shellkernel", ["mollified", "classical"] as const, "mollified");
  let rungs = Math.round(num("rungs", 3, 1, MAX_RUNGS));
  let cut: number | null = q.has("cut") ? num("cut", 0, -1e9, 1e9) : null;
  const view0 = pick("view", ["oblique", "strike", "cross", "top"] as const, "oblique");
  const faults0 = pick("faults", ["both", "master", "population", "none"] as const, "both");
  const look0 = pick("look", ["dark", "light"] as const, "dark");

  const sel = (name: string, opts: [string, string][], value: string, onChange: (v: string) => void) => {
    const wrap = root.querySelector<HTMLElement>(`[data-ctl="${name}"]`);
    if (!wrap) return null;
    const s = document.createElement("select");
    for (const [v, label] of opts) {
      const o = document.createElement("option");
      o.value = v; o.textContent = label; o.selected = v === value;
      s.appendChild(o);
    }
    s.addEventListener("change", () => onChange(s.value));
    wrap.appendChild(s);
    return s;
  };
  const btn = (name: string, label: string, onClick: () => void) => {
    const wrap = root.querySelector<HTMLElement>(`[data-ctl="${name}"]`);
    if (!wrap) return null;
    const b = document.createElement("button");
    b.type = "button"; b.textContent = label;
    b.addEventListener("click", onClick);
    wrap.appendChild(b);
    return b;
  };
  const range = (name: string, min: number, max: number, step: number, value: number,
                 fmt: (v: number) => string, onInput: (v: number) => void) => {
    const wrap = root.querySelector<HTMLElement>(`[data-ctl="${name}"]`);
    if (!wrap) return null;
    const box = document.createElement("span");
    box.className = "rng";
    const r = document.createElement("input");
    r.type = "range"; r.min = String(min); r.max = String(max); r.step = String(step); r.value = String(value);
    const out = document.createElement("span");
    out.className = "val"; out.textContent = fmt(value);
    r.addEventListener("input", () => { out.textContent = fmt(Number(r.value)); onInput(Number(r.value)); });
    box.append(r, out);
    wrap.appendChild(box);
    return { input: r, out };
  };

  // --- the paint -----------------------------------------------------------
  const scale = { lo: 1, hi: 2 };
  const bar = root.querySelector<HTMLElement>("[data-bar]");
  const barLo = root.querySelector<HTMLElement>("[data-bar-lo]");
  const barHi = root.querySelector<HTMLElement>("[data-bar-hi]");
  const barLabel = root.querySelector<HTMLElement>("[data-bar-label]");
  let lamFirst: Float32Array, count: Uint16Array, slip: Float32Array, ff: Float32Array;
  let evLam: Float32Array, footIdx: Uint16Array, footOff: Uint32Array, footK: Uint32Array;
  const t = new Float32Array(man.n_elements);

  async function loadKernel() {
    [lamFirst, count, slip, ff, evLam, footIdx, footOff, footK] = await Promise.all([
      p.array(`${kernel}.lam_first`), p.array<Uint16Array>(`${kernel}.count`),
      p.array(`${kernel}.slip_m`), p.array("ff_over_lam0"),
      p.array(`${kernel}.ev_lam`), p.array<Uint16Array>(`${kernel}.foot_idx`),
      p.array<Uint32Array>(`${kernel}.foot_off`), p.array<Uint32Array>(`${kernel}.foot_k`),
    ]);
  }

  function repaint() {
    const table = paint === "slip" ? MAGMA : VIRIDIS;
    if (paint === "first") { scale.lo = 1; scale.hi = 2; }
    else if (paint === "count") { scale.lo = 0; scale.hi = p99(count); }
    else { scale.lo = 0; scale.hi = p99(slip); }
    for (let e = 0; e < t.length; e++) {
      const lf = lamFirst[e];
      if (lf < 0 || lf > lam) { t[e] = ff[e] < 0 ? NaN : -1; continue; }
      const v = paint === "first" ? lf : paint === "count" ? count[e] : slip[e];
      t[e] = (v - scale.lo) / (scale.hi - scale.lo);
    }
    view.paint(t, table);
    if (bar) bar.style.background = cssRamp(table);
    if (barLo) barLo.textContent = scale.lo.toFixed(paint === "first" ? 1 : 0);
    if (barHi) barHi.textContent = paint === "slip" ? scale.hi.toFixed(2) : scale.hi.toFixed(paint === "first" ? 1 : 0);
    if (barLabel) barLabel.textContent = PAINT_LABEL[paint] + (paint === "first" ? "" : ", by the load shown");
    writeLegend();
  }
  function p99(v: ArrayLike<number>): number {
    const a = Array.from(v).filter((x) => x > 0).sort((x, y) => x - y);
    return a.length ? a[Math.floor(0.99 * (a.length - 1))] : 1;
  }

  function writeLegend() {
    const s = man.kernels[kernel];
    const nSlipped = countAt(lam);
    legend.innerHTML =
      `<b>${kernel}</b> kernel, load ${lam.toFixed(2)} λ₀ (λ₀ = ${(s.lam0 * 1e3).toFixed(1)} MPa): ` +
      `${nSlipped[0]} of ${man.n_master} master elements and ${nSlipped[1]} of ` +
      `${man.n_elements - man.n_master} population elements have slipped; ` +
      `${eventsAt(lam)} of ${s.n_events} events so far. ` +
      (shellScene !== "none" ? `Shells: ${shellKernel} ${shellScalar.replace("_", " ")}, ${shellScene} scene` +
        (shownLoad !== null ? ` at ${shownLoad.toFixed(1)} λ₀.` : ", the end state.") : "");
  }
  function countAt(l: number): [number, number] {
    let a = 0, b = 0;
    for (let e = 0; e < lamFirst.length; e++) {
      const lf = lamFirst[e];
      if (lf >= 0 && lf <= l) { if (e < man.n_master) a++; else b++; }
    }
    return [a, b];
  }
  function eventsAt(l: number): number {
    let lo = 0, hi = evLam.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (evLam[mid] <= l) lo = mid + 1; else hi = mid; }
    return lo;
  }

  // --- the animation: the load ramps, footprints flash --------------------
  let lastFlash = -1;
  const lamCtl = range("load", 1.0, 2.0, 0.002, lam, (v) => `${v.toFixed(3)} λ₀`, (v) => {
    lam = v; playing = false; repaint(); followLoad();
  });
  let raf = 0;
  function step(ts: number) {
    if (!playing) return;
    const prev = lam;
    lam = Math.min(2.0, lam + 0.0025);
    if (lamCtl) { lamCtl.input.value = String(lam); lamCtl.out.textContent = `${lam.toFixed(3)} λ₀`; }
    repaint();
    followLoad();
    // the biggest footprint that fell in this step flashes
    let best = -1, bestN = 0;
    for (let w = 0; w < footK.length; w++) {
      const k = footK[w];
      const l = evLam[k];
      if (l > prev && l <= lam) {
        const n = footOff[w + 1] - footOff[w];
        if (n > bestN) { bestN = n; best = w; }
      }
    }
    if (best >= 0 && bestN >= 25) {
      view.flash(footIdx.subarray(footOff[best], footOff[best + 1]), 0.85);
      lastFlash = ts;
    }
    if (lam >= 2.0) { playing = false; return; }
    raf = requestAnimationFrame(step);
  }
  btn("play", "play the loading", () => {
    if (playing) { playing = false; return; }
    if (lam >= 2.0) lam = 1.0;
    playing = true;
    raf = requestAnimationFrame(step);
  });
  void lastFlash; void raf;

  // --- controls ------------------------------------------------------------
  sel("kernel", kernels.map((k) => [k, k]), kernel, async (v) => {
    kernel = v; await loadKernel(); repaint();
  });
  sel("paint", (["first", "count", "slip"] as Paint[]).map((k) => [k, PAINT_LABEL[k]]), paint, (v) => {
    paint = v as Paint; repaint();
  });
  const scenes = ["none", ...sceneNames];
  sel("shells", scenes.map((s) => [s, s === "none" ? "none" :
      `${s} (${man.scenes![s].spacing_over_eps.toFixed(1)} eps${man.scenes![s].loads ? ", follows the load" : ""})`]),
      shellScene, (v) => { shellScene = v; void refreshShells(); });
  sel("scalar", [["von_mises", "von Mises shells"], ["dcfs", "Coulomb lobes on the master's plane"]],
      shellScalar, (v) => { shellScalar = v; void refreshShells(); });
  sel("shellkernel", [["mollified", "mollified"], ["classical", "classical"]], shellKernel,
      (v) => { shellKernel = v; void refreshShells(); });
  sel("ladder", [["pct", "percentiles of the field"], ["log", "20, 50, 100, 200, 500 MPa"]], ladder,
      (v) => { ladder = v; void refreshShells(); });
  range("rungs", 1, MAX_RUNGS, 1, rungs, (v) => `${v} shell${v > 1 ? "s" : ""}`, (v) => { rungs = v; void refreshShells(); });
  const { lo, hi } = man.box;
  range("cut", lo[0] - 0.5, hi[0] + 0.5, 0.05, cut ?? hi[0] + 0.5, (v) => v > hi[0] + 0.4 ? "no cut" : `x < ${v.toFixed(2)} km`,
        (v) => { cut = v > hi[0] + 0.4 ? null : v; view.setCut(cut); });
  if (cut !== null) view.setCut(cut);
  sel("faults", [["both", "master and population"], ["master", "master only"],
                 ["population", "population only"], ["none", "hidden"]], faults0, (v) => {
    view.setFaults(v === "both" || v === "master", v === "both" || v === "population");
  });
  if (faults0 !== "both") view.setFaults(faults0 === "master", faults0 === "population");
  for (const v of ["oblique", "strike", "cross", "top"] as View[]) btn("view", v, () => view.view(v));
  sel("look", [["dark", "dark plate"], ["light", "white plate"]], look0, (v) => {
    view.setLook(v === "light");
    canvasEl.style.background = v === "light" ? "#fbfbfa" : "#0b0d12";
  });
  if (look0 === "light") { view.setLook(true); canvasEl.style.background = "#fbfbfa"; }
  btn("shot", "save PNG", () => {
    const a = document.createElement("a");
    a.href = view.screenshot();
    a.download = `damagezone_${kernel}_${paint}_${lam.toFixed(2)}.png`;
    a.click();
  });

  /** For a scene sampled per load, the level at or below the load shown. */
  function shellLoad(): number | null {
    const loads = man.scenes?.[shellScene]?.loads;
    if (!loads) return null;
    let best: number | null = null;
    for (const L of loads) if (L <= lam + 1e-9 && (best === null || L > best)) best = L;
    return best;
  }
  let shownLoad: number | null = null;
  function followLoad() {
    if (shellScene !== "none" && man.scenes?.[shellScene]?.loads && shellLoad() !== shownLoad) void refreshShells();
  }

  async function refreshShells() {
    // the innermost `rungs` levels of the chosen ladder (a lobe pair counts once)
    const selected = (s: Surface) =>
      s.scene === shellScene && s.kernel === shellKernel && s.scalar === shellScalar &&
      (s.ladder ?? "pct") === ladder && s.rung >= (s.rungs ?? 4) - rungs;
    const atLoad = shellLoad();
    shownLoad = atLoad;
    const want = (man.surfaces ?? []).filter((s) => selected(s) && (s.load === undefined || s.load === atLoad));
    if (shellScene === "none" || !want.length) {
      await view.showShells(base, []);
      if (shellScene !== "none" && atLoad === null) status.textContent = "no shells below the first sampled load";
      writeLegend();
      return;
    }
    status.textContent = "loading shells…";
    // a scene with a centre is a slab somewhere inside the system: fly to it
    const sc = man.scenes?.[shellScene];
    if (sc?.centre) {
      const g = sc.grid;
      view.focus(sc.centre, 3 * Math.max(...g.dims) * g.spacing);
    }
    try {
      const ok = await view.showShells(base, want);
      if (ok) status.textContent = (atLoad === null ? "" : `at ${atLoad.toFixed(1)} λ₀: `) + want.map((s) =>
        `${s.scalar === "dcfs" ? "dCFS " : ""}${s.level_MPa.toFixed(s.level_MPa % 1 ? 1 : 0)} MPa` +
        `${(s.ladder ?? "pct") === "pct" && s.scalar !== "dcfs" ? " (" + s.level_tag + ")" : ""}, ${s.triangles} tri`).join("; ");
      // the other loads of this selection, fetched behind the scenes
      if (atLoad !== null) void view.prefetch(base, (man.surfaces ?? []).filter((s) => selected(s) && s.load !== atLoad));
    } catch (e) {
      status.textContent = `shells failed: ${e}`;
    }
    writeLegend();
  }

  await loadKernel();
  repaint();
  status.textContent = `${man.n_elements} elements on ${man.n_faults} faults; h ${man.h_km} km, eps ${man.eps_km.toFixed(3)} km`;
  if (view0 !== "oblique") view.view(view0);
  if (shellScene !== "none") await refreshShells();
}
