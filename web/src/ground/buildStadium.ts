import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { FIELD_SPOTS, XI_POS } from "./fieldSpots";
import type { Vec3 } from "./flight";
import { buildPlayer, PLAYER_SCALE, POSES, STRIKER, type Kit, type PoseName } from "./players";
import type { AngleRange, VenueStyle } from "./styles";
import type { VenueData } from "./venueData";

const TAU = Math.PI * 2;

export type BuildOptions = {
  /** Buildings with no vertex within this many metres of the pitch are dropped. */
  cityRadius?: number;
};

export const DEFAULT_CITY_RADIUS = 650;

/** The MI end is north (z = -9); `t` runs 0 (team 1's end) to 1 (team 2's end). */
export const ballZ = (t: number) => 9 * (2 * t - 1);

/** Where the camera rests above a venue. */
export function cameraFor(data: VenueData): Vec3 {
  const R = Math.max(...data.prof.outer);
  return [R * 0.3, R * 1.35, R * 1.95];
}

function rng(seed: number) {
  let s = seed;
  return () => (s = (s * 16807) % 2147483647) / 2147483647;
}

function canvasTex(
  w: number,
  h: number,
  draw: (g: CanvasRenderingContext2D, w: number, h: number) => void,
  rx = 1,
  ry = 1,
) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const g = c.getContext("2d");
  if (g) draw(g, w, h); // jsdom has no 2D context; the texture is then blank
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(rx, ry);
  t.anisotropy = 4;
  return t;
}

const std = (o: THREE.MeshStandardMaterialParameters) =>
  new THREE.MeshStandardMaterial({
    roughness: 0.85,
    metalness: 0,
    side: THREE.DoubleSide,
    ...o,
  });

type BandOpts = {
  rIn: (a: number) => number;
  rOut: (a: number) => number;
  y0: number;
  y1: number;
  sag?: number;
  K?: number;
  seg?: number;
  ranges?: AngleRange[];
  mat: THREE.Material;
  cast?: boolean;
};

// a ring between two radius functions of angle; rIn === rOut gives a vertical wall
function band({
  rIn,
  rOut,
  y0,
  y1,
  sag = 0,
  K = 1,
  seg = 180,
  ranges = [[0, TAU]],
  mat,
  cast = false,
}: BandOpts) {
  const pos: number[] = [];
  const uv: number[] = [];
  const idx: number[] = [];
  for (const [a0, a1] of ranges) {
    const n = Math.max(2, Math.ceil((seg * (a1 - a0)) / TAU));
    const base = pos.length / 3;
    for (let i = 0; i <= n; i++) {
      const a = a0 + ((a1 - a0) * i) / n;
      const c = Math.cos(a);
      const s = Math.sin(a);
      const ri = rIn(a);
      const ro = rOut(a);
      for (let k = 0; k <= K; k++) {
        const t = k / K;
        const r = ri + (ro - ri) * t;
        pos.push(r * c, y0 + (y1 - y0) * t - sag * Math.sin(Math.PI * t), r * s);
        uv.push(a / TAU, t);
      }
    }
    for (let i = 0; i < n; i++)
      for (let k = 0; k < K; k++) {
        const p = base + i * (K + 1) + k;
        const q = p + K + 1;
        idx.push(p, q, p + 1, q, q + 1, p + 1);
      }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  const m = new THREE.Mesh(g, mat);
  m.castShadow = cast;
  m.receiveShadow = true;
  return m;
}

// a filled disc whose edge follows r(a); planar UVs so stripes stay straight
function disc(r: (a: number) => number, y: number, mat: THREE.Material, span: number) {
  const pos = [0, y, 0];
  const uv = [0.5, 0.5];
  const idx: number[] = [];
  const n = 180;
  for (let i = 0; i <= n; i++) {
    const a = (i * TAU) / n;
    const rr = r(a);
    const x = Math.cos(a) * rr;
    const z = Math.sin(a) * rr;
    pos.push(x, y, z);
    uv.push(x / span + 0.5, z / span + 0.5);
    if (i) idx.push(0, i + 1, i);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  const m = new THREE.Mesh(g, mat);
  m.receiveShadow = true;
  return m;
}

function gapRanges(skip: number[], half: number): AngleRange[] {
  if (!skip.length) return [[0, TAU]];
  const s = skip.map((a) => [a - half, a + half]).sort((x, y) => x[0] - y[0]);
  const out: AngleRange[] = [];
  let cur = s[s.length - 1][1] - TAU;
  for (const [a, b] of s) {
    out.push([cur, a]);
    cur = b;
  }
  return out;
}

// intersect angle ranges with [a0, a1], allowing for wrap-around
function clipRanges(ranges: AngleRange[], a0: number, a1: number): AngleRange[] {
  const out: AngleRange[] = [];
  for (const [r0, r1] of ranges)
    for (const k of [-TAU, 0, TAU]) {
      const s = Math.max(r0 + k, a0);
      const e = Math.min(r1 + k, a1);
      if (e > s + 1e-4) out.push([s, e]);
    }
  return out;
}

function sample(arr: number[], a: number) {
  const n = arr.length;
  const f = ((((a % TAU) + TAU) % TAU) / TAU) * n;
  const i = Math.floor(f) % n;
  const t = f - Math.floor(f);
  return arr[i] * (1 - t) + arr[(i + 1) % n] * t;
}

function shapeOf(flat: ArrayLike<number | string>, start = 0) {
  const sh = new THREE.Shape();
  for (let i = start; i < flat.length; i += 2) {
    const x = flat[i] as number;
    const z = flat[i + 1] as number;
    if (i === start) sh.moveTo(x, -z);
    else sh.lineTo(x, -z);
  }
  return sh;
}

// does any vertex of a footprint [h, x, z, x, z, ...] lie within r metres of the pitch?
function nearPitch(b: number[], r: number) {
  for (let i = 1; i + 1 < b.length; i += 2)
    if (Math.hypot(b[i], b[i + 1]) <= r) return true;
  return false;
}

// OSM footprints -> one merged mesh of extruded buildings
function city(list: number[][], V: VenueStyle, rand: () => number) {
  if (!list.length) {
    // some venues (Raipur) have no mapped buildings
    const empty = new THREE.Group();
    empty.name = "buildings";
    return empty;
  }
  const geos: THREE.BufferGeometry[] = [];
  const c0 = new THREE.Color(V.cityColors[0]);
  const c1 = new THREE.Color(V.cityColors[1]);
  const c = new THREE.Color();
  for (const b of list) {
    const h = b[0] || V.defaultH(rand);
    const g = new THREE.ExtrudeGeometry(shapeOf(b, 1), {
      depth: h,
      bevelEnabled: false,
    });
    g.rotateX(-Math.PI / 2);
    c.copy(c0).lerp(c1, rand());
    const n = g.attributes.position.count;
    const col = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      col[i * 3] = c.r;
      col[i * 3 + 1] = c.g;
      col[i * 3 + 2] = c.b;
    }
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    g.clearGroups();
    geos.push(g);
  }
  const m = new THREE.Mesh(
    mergeGeometries(geos),
    new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.9 }),
  );
  m.name = "buildings";
  m.castShadow = m.receiveShadow = true;
  m.raycast = () => {}; // taps go to fielders, never to a thousand building triangles
  return m;
}

// polylines -> flat ribbons (rails, roads)
function ribbons(
  lines: number[][],
  widthOf: (l: number[]) => number,
  start: number,
  mat: THREE.Material,
  y: number,
) {
  const pos: number[] = [];
  const idx: number[] = [];
  for (const L of lines) {
    const w = widthOf(L) / 2;
    for (let i = start; i + 3 < L.length; i += 2) {
      const x1 = L[i];
      const z1 = L[i + 1];
      const x2 = L[i + 2];
      const z2 = L[i + 3];
      const dx = x2 - x1;
      const dz = z2 - z1;
      const len = Math.hypot(dx, dz) || 1;
      const nx = (-dz / len) * w;
      const nz = (dx / len) * w;
      const b = pos.length / 3;
      pos.push(x1 + nx, y, z1 + nz, x1 - nx, y, z1 - nz, x2 + nx, y, z2 + nz, x2 - nx, y, z2 - nz);
      idx.push(b, b + 2, b + 1, b + 1, b + 2, b + 3);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  const m = new THREE.Mesh(g, mat);
  m.receiveShadow = true;
  return m;
}

/** Free the GPU resources of a stadium built by `buildStadium`. */
export function disposeGroup(root: THREE.Object3D) {
  root.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose();
    const mats = ([] as THREE.Material[]).concat(m.material ?? []);
    for (const mt of mats) {
      (mt as THREE.MeshStandardMaterial).map?.dispose();
      mt.dispose();
    }
  });
}

/** Paint the team kits: fielders share one shirt material, the batters another. */
export function paintKits(root: THREE.Object3D, fielding: string, batting: string) {
  (root.userData.fielderMaterial as THREE.MeshStandardMaterial | undefined)?.color.set(fielding);
  (root.userData.batterMaterial as THREE.MeshStandardMaterial | undefined)?.color.set(batting);
}

/**
 * The 3D ground: the OSM city, the field, the pitch, the stands and roofs
 * shaped by the venue's outline, a `"fielders"` group and the `"ball"`.
 */
export function buildStadium(
  data: VenueData,
  V: VenueStyle,
  opts: BuildOptions = {},
): THREE.Group {
  const cityRadius = opts.cityRadius ?? DEFAULT_CITY_RADIUS;
  const O = {
    buildings: data.buildings ?? [],
    water: data.water ?? [],
    rails: data.rails ?? [],
    roads: data.roads ?? [],
    grounds: data.grounds ?? [],
  };
  const G = new THREE.Group();
  const rF = (a: number) => sample(data.prof.field, a); // outfield edge (OSM)
  const rO = (a: number) => sample(data.prof.outer, a); // stadium outer edge (OSM)
  const rS = (a: number) => rF(a) + 3; // stands start behind the boards
  const at = (t: number) => (a: number) => rS(a) + (rO(a) - rS(a)) * t; // fraction through the stands

  // one material per colour, shared by every mesh that wants it
  const cache = new Map<string, THREE.MeshStandardMaterial>();
  const mat = (
    color: string,
    extra: THREE.MeshStandardMaterialParameters = {},
    tag = "",
  ) => {
    const k = `${color}|${tag}|${JSON.stringify(extra)}`;
    let m = cache.get(k);
    if (!m) {
      m = std({ color, ...extra });
      cache.set(k, m);
    }
    return m;
  };
  const flat = (
    w: number,
    d: number,
    color: string,
    x: number,
    z: number,
    y = 0.02,
  ) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, d), mat(color));
    m.rotation.x = -Math.PI / 2;
    m.position.set(x, y, z);
    m.receiveShadow = true;
    return m;
  };
  const flatPoly = (flatXZ: ArrayLike<number | string>, color: string, y: number) => {
    const g = new THREE.ShapeGeometry(shapeOf(flatXZ, 1));
    g.rotateX(-Math.PI / 2);
    const m = new THREE.Mesh(g, mat(color));
    m.position.y = y;
    m.receiveShadow = true;
    return m;
  };

  G.add(flat(4000, 4000, V.ground, 0, 0, -0.3));

  // surroundings from OSM
  const rand = rng(V.seed);
  for (const w of O.water) if (w[0] === "w") G.add(flatPoly(w, "#5E8DA3", -0.1));
  const coast = O.water.filter((w) => w[0] === "c");
  if (coast.length) {
    // close the coastline far out to sea (sea is on the side away from the stadium)
    const pts: [number, number][] = [];
    coast.forEach((w) => {
      for (let i = 1; i < w.length; i += 2) pts.push([w[i] as number, w[i + 1] as number]);
    });
    pts.sort((p, q) => p[1] - q[1]);
    const side = pts.reduce((s, p) => s + p[0], 0) < 0 ? -2500 : 2500;
    const poly = [0, ...pts.flat(), side, pts[pts.length - 1][1] + 2000, side, pts[0][1] - 2000];
    G.add(flatPoly(poly, "#3F6F8F", -0.12));
  }
  O.grounds.forEach((g) => G.add(flatPoly(g, g[0] === "g" ? "#5E9A5C" : "#A27358", 0.01)));
  if (O.roads.length) G.add(ribbons(O.roads, (L) => L[0], 1, mat(V.road), -0.05));
  if (O.rails.length) G.add(ribbons(O.rails, () => 3.5, 0, mat("#5E5248"), -0.04));
  G.add(city(O.buildings.filter((b) => nearPitch(b, cityRadius)), V, rand));

  // outfield, rope, 30-yard circle, pitch
  const grass = std({
    map: canvasTex(512, 512, (g, w, h) => {
      for (let i = 0; i < 16; i++) {
        g.fillStyle = i % 2 ? "#3C8A4B" : "#347C42";
        g.fillRect(0, (i * h) / 16, w, h / 16 + 1);
      }
    }),
  });
  G.add(disc((a) => rS(a), 0.02, grass, 2 * Math.max(...data.prof.field) + 20));
  G.add(
    band({
      rIn: (a) => rF(a) - 5,
      rOut: (a) => rF(a) - 4.3,
      y0: 0.06,
      y1: 0.06,
      mat: mat("#F6F5EE"),
    }),
  );
  const dashes: AngleRange[] = [];
  for (let i = 0; i < 72; i += 2) dashes.push([(i * TAU) / 72, ((i + 1) * TAU) / 72]);
  G.add(
    band({
      rIn: (a) => Math.hypot(27.4 * Math.cos(a), 37.5 * Math.sin(a)),
      rOut: (a) => Math.hypot(27.75 * Math.cos(a), 37.85 * Math.sin(a)),
      y0: 0.05,
      y1: 0.05,
      ranges: dashes,
      mat: mat("#E9F1E6", { transparent: true, opacity: 0.6 }),
    }),
  );
  if (V.wideSquare) G.add(flat(28, 26, "#C8B07C", 0, 0, 0.04));
  G.add(flat(V.wideSquare ? 8 : 6, 26, "#BFA574", 0, 0, 0.05));
  G.add(flat(3.05, 20.12, "#D9C291", 0, 0, 0.07));
  for (const z of [-8.84, 8.84]) G.add(flat(4.2, 0.12, "#FFFFFF", 0, z, 0.09));
  const stumpGeo = new THREE.CylinderGeometry(0.09, 0.09, 2.2);
  for (const z of [-10.06, 10.06])
    for (const x of [-0.5, 0, 0.5]) {
      const st = new THREE.Mesh(stumpGeo, mat("#FFFFFF"));
      st.position.set(x, 1.1, z);
      st.castShadow = true;
      G.add(st);
    }

  // stands, shaped by the OSM outline; a seat list is cycled over 12 sectors
  const pavs = V.pavilions ?? [];
  const roofs = V.roofs ?? [];
  const pr = gapRanges(
    pavs.filter((p) => p.gap).map((p) => p.a),
    0.13,
  );
  const sectors = (ranges: AngleRange[], n: number) => {
    const out: AngleRange[][] = [];
    for (let s = 0; s < n; s++) out.push(clipRanges(ranges, (s * TAU) / n, ((s + 1) * TAU) / n));
    return out;
  };
  const seatCache: Record<string, THREE.MeshStandardMaterial> = {};
  const seat = (c: string) =>
    (seatCache[c] ||= std({
      map: canvasTex(
        64,
        64,
        (g, w, h) => {
          g.fillStyle = c;
          g.fillRect(0, 0, w, h);
          g.fillStyle = "rgba(0,0,0,.22)";
          for (let y = 0; y < h; y += 8) g.fillRect(0, y, w, 2);
          g.fillStyle = "rgba(0,0,0,.35)";
          g.fillRect(0, 0, 3, h);
        },
        70,
        14,
      ),
    }));
  G.add(band({ rIn: rS, rOut: rS, y0: 0, y1: V.tiers[0].y0, mat: mat("#2F3A44") }));
  V.tiers.forEach((t) => {
    const cols = ([] as string[]).concat(t.seat);
    if (cols.length === 1)
      G.add(band({ rIn: at(t.t0), rOut: at(t.t1), y0: t.y0, y1: t.y1, ranges: pr, mat: seat(cols[0]) }));
    else
      sectors(pr, 12).forEach(
        (rg, i) =>
          rg.length &&
          G.add(
            band({
              rIn: at(t.t0),
              rOut: at(t.t1),
              y0: t.y0,
              y1: t.y1,
              ranges: rg,
              mat: seat(cols[i % cols.length]),
            }),
          ),
      );
  });
  V.tiers.slice(1).forEach((t, i) =>
    G.add(
      band({
        rIn: at(t.t0),
        rOut: at(t.t0),
        y0: V.tiers[i].y1,
        y1: t.y0,
        ranges: pr,
        mat: mat(V.bandColor || "#59636E", { roughness: 0.35 }),
      }),
    ),
  );
  const top = V.tiers[V.tiers.length - 1];
  G.add(
    band({
      rIn: at(top.t1),
      rOut: at(top.t1),
      y0: top.y1,
      y1: Math.max(top.y1 + 1, V.wallH),
      mat: mat("#8D96A0"),
    }),
  );
  G.add(
    band({
      rIn: rO,
      rOut: rO,
      y0: 0,
      y1: V.wallH,
      cast: true,
      mat: std({
        map: canvasTex(
          64,
          64,
          (g, w, h) => {
            g.fillStyle = V.wallColor;
            g.fillRect(0, 0, w, h);
            g.fillStyle = "rgba(60,70,80,.25)";
            g.fillRect(0, 0, 6, h);
            g.fillRect(0, h * 0.45, w, 4);
          },
          90,
          1,
        ),
      }),
    }),
  );
  if (V.plaza)
    G.add(
      band({ rIn: rO, rOut: (a) => rO(a) + 26, y0: 0.1, y1: 0.1, mat: mat("#E4E1DA") }),
    );

  // pavilion blocks
  pavs.forEach((p) => {
    const a = p.a;
    const r = rS(a) + (rO(a) - rS(a)) * (p.gap ? 0.5 : 0.62);
    const depth = (rO(a) - rS(a)) * (p.gap ? 0.9 : 0.6);
    const b = new THREE.Mesh(
      new THREE.BoxGeometry(depth, p.h, p.w),
      mat(p.color, { side: THREE.FrontSide }),
    );
    b.position.set(Math.cos(a) * r, p.h / 2, Math.sin(a) * r);
    b.rotation.y = -a;
    b.castShadow = b.receiveShadow = true;
    G.add(b);
    if (p.glass) {
      const gr = r - depth / 2 - 0.3;
      const glass = new THREE.Mesh(
        new THREE.PlaneGeometry(p.w - 2, p.h * 0.35),
        mat("#24303C", { roughness: 0.2, metalness: 0.3 }),
      );
      glass.position.set(Math.cos(a) * gr, p.h * 0.65, Math.sin(a) * gr);
      glass.rotation.y = -a - Math.PI / 2;
      G.add(glass);
    }
  });

  // roofs: sawtooth panels or a solid ring, over all or part of the ground
  const roofCache: Record<string, THREE.MeshStandardMaterial> = {};
  const roofMat = (c: string, seams: boolean) =>
    (roofCache[c + seams] ||= std({
      color: c,
      roughness: 0.5,
      emissive: c > "#C" ? "#3A3A38" : "#000000",
      map: seams
        ? canvasTex(
            64,
            8,
            (g, w, h) => {
              g.fillStyle = "#FFFFFF";
              g.fillRect(0, 0, w, h);
              g.fillStyle = "#C9CDD2";
              g.fillRect(0, 0, 3, h);
            },
            110,
            1,
          )
        : null,
    }));
  const ribMat = mat("#5C6670");
  const lamp = mat("#FFFDF2", { emissive: "#FFF6D8", emissiveIntensity: 0.6 });
  roofs.forEach((R) => {
    const rIn = at(R.t0);
    const rr = R.ranges || [[0, TAU] as AngleRange];
    const cols = R.colors || [R.color || "#FBFBF8"];
    if (R.style === "petals") {
      let k = 0;
      for (const [a0, a1] of rr) {
        const n = Math.max(1, Math.round((a1 - a0) / (TAU / (R.count ?? 24))));
        const step = (a1 - a0) / n;
        for (let j = 0; j < n; j++, k++) {
          const s = a0 + j * step;
          G.add(
            band({
              rIn,
              rOut: rO,
              y0: R.y0,
              y1: R.y1,
              sag: R.sag,
              K: 6,
              seg: 240,
              ranges: [[s + 0.018, s + step - 0.018]],
              mat: roofMat(cols[k % cols.length], false),
              cast: true,
            }),
          );
          const w = rO(s) - rIn(s);
          const rm = rIn(s) + w / 2;
          const rib = new THREE.Mesh(new THREE.BoxGeometry(w + 2, 1.4, 1.1), ribMat);
          rib.position.set(Math.cos(s) * rm, (R.y0 + R.y1) / 2 + 1.5, Math.sin(s) * rm);
          rib.rotation.y = -s;
          rib.rotation.z = Math.atan2(R.y1 - R.y0, w);
          rib.castShadow = true;
          G.add(rib);
        }
      }
    } else
      G.add(
        band({
          rIn,
          rOut: rO,
          y0: R.y0,
          y1: R.y1,
          sag: R.sag,
          K: 6,
          ranges: rr,
          mat: roofMat(cols[0], !!R.seams),
          cast: true,
        }),
      );
    for (let i = 0; i < 48; i++) {
      // floodlight bars along the roof's inner edge
      const a = (i * TAU) / 48;
      if (!rr.some(([a0, a1]) => [a - TAU, a, a + TAU].some((x) => x > a0 && x < a1))) continue;
      const r = rIn(a) + 1;
      const l = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.6, 4), lamp);
      l.position.set(Math.cos(a) * r, R.y0 + 1.2, Math.sin(a) * r);
      l.rotation.y = -a + Math.PI / 2;
      G.add(l);
    }
  });

  // floodlight pylons, stair cores and hills
  if (V.towers) {
    const T = V.towers;
    T.angles.forEach((a) => {
      const r = rO(a) + 9;
      const pole = new THREE.Mesh(
        new THREE.CylinderGeometry(0.9, 1.6, T.h, 8),
        mat("#9AA2AA"),
      );
      pole.position.set(Math.cos(a) * r, T.h / 2, Math.sin(a) * r);
      pole.castShadow = true;
      G.add(pole);
      const head = new THREE.Mesh(new THREE.BoxGeometry(2, 7, 11), lamp);
      head.position.set(Math.cos(a) * (r - 1.5), T.h + 2, Math.sin(a) * (r - 1.5));
      head.rotation.y = -a;
      head.rotation.z = 0.35;
      G.add(head);
    });
  }
  if (V.cores) {
    const C = V.cores;
    C.angles.forEach((a) => {
      const r = rO(a) + C.r * 0.4;
      const c = new THREE.Mesh(
        new THREE.CylinderGeometry(C.r, C.r, C.h, 20),
        mat("#DAD7D0"),
      );
      c.position.set(Math.cos(a) * r, C.h / 2, Math.sin(a) * r);
      c.castShadow = c.receiveShadow = true;
      G.add(c);
    });
  }
  if (V.mountains) {
    // Dhauladhar range to the north
    const hr = rng(5);
    for (let i = 0; i < 9; i++) {
      const h = 260 + hr() * 380;
      const m = new THREE.Mesh(
        new THREE.ConeGeometry(300 + hr() * 260, h, 7),
        mat(i % 2 ? "#6E7A60" : "#7F8A70", { side: THREE.FrontSide, flatShading: true }),
      );
      m.position.set(-1300 + i * 330 + hr() * 80, h / 2 - 20, -1050 - hr() * 500);
      G.add(m);
      const cap = new THREE.Mesh(
        new THREE.ConeGeometry(70, h * 0.22, 7),
        mat("#F4F6F8", { side: THREE.FrontSide, flatShading: true }),
      );
      cap.position.set(m.position.x, h - h * 0.11 - 20, m.position.z);
      G.add(cap);
    }
  }

  // ball + fielders (drawn bigger than life so they read on a phone)
  const ball = new THREE.Mesh(
    new THREE.SphereGeometry(1.1, 20, 14),
    mat("#C8102E", { roughness: 0.4, side: THREE.FrontSide }),
  );
  ball.name = "ball";
  ball.position.set(0, 1.2, ballZ(0.5));
  ball.castShadow = true;
  G.add(ball);

  // players: the fielding XI (tappable), two batters and two umpires
  const low = (color: string) => mat(color, { side: THREE.FrontSide, flatShading: true });
  const fielderMat = std({ color: "#ffffff", side: THREE.FrontSide, flatShading: true });
  const batterMat = std({ color: "#ffffff", side: THREE.FrontSide, flatShading: true });
  G.userData.fielderMaterial = fielderMat;
  G.userData.batterMaterial = batterMat;
  const skins = ["#C68863", "#8D5A3B", "#E3B38A"].map(low);
  const kit = (shirt: THREE.Material, i: number, extra: Partial<Kit> = {}): Kit => ({
    shirt,
    trousers: low("#F3F2EC"),
    skin: skins[i % skins.length],
    shoes: low("#25262B"),
    head: shirt,
    headwear: "cap",
    ...extra,
  });
  const place = (p: THREE.Object3D, x: number, z: number, face: Vec3) => {
    p.scale.setScalar(PLAYER_SCALE);
    p.position.set(x, 0, z);
    p.lookAt(face[0], 0, face[2]);
    return p;
  };
  const poseFor = (i: number): PoseName =>
    XI_POS[i] === "keeping" ? "keeper" : XI_POS[i] === "slip" ? "slip" : XI_POS[i] === "bowling" ? "bowler" : "ready";

  const hitGeo = new THREE.CylinderGeometry(0.6, 0.6, 2, 6); // life-size metres, scaled with the player
  const hitMat = new THREE.MeshBasicMaterial();
  const fielders = new THREE.Group();
  fielders.name = "fielders";
  FIELD_SPOTS.forEach(([fx, fz], i) => {
    const a = Math.atan2(fz, fx);
    const r = Math.hypot(fx, fz) * rF(a) * 0.86;
    const f = place(buildPlayer(POSES[poseFor(i)], kit(fielderMat, i)), Math.cos(a) * r, Math.sin(a) * r, STRIKER);
    const hit = new THREE.Mesh(hitGeo, hitMat); // invisible, easy to tap on a phone
    hit.visible = false;
    hit.position.y = 1;
    f.add(hit);
    f.userData.i = i;
    fielders.add(f);
  });
  G.add(fielders);

  const bat = low("#D9B77E");
  const others = new THREE.Group();
  others.name = "others";
  others.add(
    place(buildPlayer(POSES.batter, kit(batterMat, 1, { headwear: "helmet", bat })), STRIKER[0], STRIKER[2], [9, 0, STRIKER[2]]),
    place(buildPlayer(POSES.standing, kit(batterMat, 2, { headwear: "helmet", bat })), 2.8, -10.4, STRIKER),
  );
  const umpire = (i: number) =>
    kit(low("#F4F4F0"), i, { trousers: low("#2C2F3B"), head: low("#EFE6D2"), headwear: "hat" });
  others.add(
    place(buildPlayer(POSES.standing, umpire(0)), 0, -13, STRIKER),
    place(buildPlayer(POSES.standing, umpire(2)), -24, 8.84, [0, 0, 8.84]),
  );
  G.add(others);
  return G;
}
