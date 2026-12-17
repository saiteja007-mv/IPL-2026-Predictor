import fs from "node:fs";
import path from "node:path";
import * as THREE from "three";
import { beforeAll, describe, expect, test, vi } from "vitest";
import { buildStadium, disposeGroup } from "./buildStadium";
import { STYLES, VENUE_KEYS } from "./styles";
import type { VenueData } from "./venueData";

function load(key: string): VenueData {
  const file = path.resolve(
    import.meta.dirname,
    "../../public/venues",
    `${key}.json`,
  );
  return JSON.parse(fs.readFileSync(file, "utf8")) as VenueData;
}

function triangles(root: THREE.Object3D, opts: { exclude?: string } = {}) {
  let n = 0;
  root.traverse((o) => {
    if (opts.exclude && o.name === opts.exclude) return;
    const m = o as THREE.Mesh;
    if (!m.isMesh) return;
    const g = m.geometry;
    n += (g.index ? g.index.count : g.attributes.position.count) / 3;
  });
  return n;
}

const KEYS = [
  "wankhede",
  "chepauk",
  "chinnaswamy",
  "eden",
  "kotla",
  "uppal",
  "sms",
  "mullanpur",
  "ekana",
  "motera",
  "dharamsala",
  "guwahati",
  "vizag",
  "raipur",
];

describe("buildStadium", () => {
  beforeAll(() => {
    // jsdom has no 2D canvas; the builder tolerates that and leaves textures blank
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  });

  test("styles exist for all 14 venues", () => {
    expect([...VENUE_KEYS].sort()).toEqual([...KEYS].sort());
    for (const key of KEYS) expect(STYLES[key].key).toBe(key);
  });

  test("every venue builds under 60k triangles excluding the buildings mesh", () => {
    for (const key of KEYS) {
      const g = buildStadium(load(key), STYLES[key]);
      expect(triangles(g, { exclude: "buildings" })).toBeLessThan(60000);
      expect(g.getObjectByName("fielders")?.children).toHaveLength(11);
      expect(g.getObjectByName("ball")).toBeTruthy();
      disposeGroup(g);
    }
  });

  test("buildings are merged into one mesh named 'buildings'", () => {
    const g = buildStadium(load("chinnaswamy"), STYLES.chinnaswamy);
    const named: THREE.Object3D[] = [];
    g.traverse((o) => {
      if (o.name === "buildings") named.push(o);
    });
    expect(named).toHaveLength(1);
    expect((named[0] as THREE.Mesh).isMesh).toBe(true);
  });

  test("venue with no buildings builds without throwing", () => {
    const raipur = load("raipur");
    expect(raipur.buildings).toHaveLength(0);
    expect(() => buildStadium(raipur, STYLES.raipur)).not.toThrow();
    const g = buildStadium({ ...raipur, buildings: undefined }, STYLES.raipur);
    expect(g.getObjectByName("fielders")).toBeTruthy();
  });

  test("materials are cached per colour", () => {
    const g = buildStadium(load("wankhede"), STYLES.wankhede);
    const mats = new Set<THREE.Material>();
    let meshes = 0;
    g.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh) {
        meshes++;
        mats.add(m.material as THREE.Material);
      }
    });
    expect(mats.size).toBeLessThan(meshes);
  });

  test("a smaller city radius drops far buildings", () => {
    const data = load("motera");
    const wide = buildStadium(data, STYLES.motera, { cityRadius: 650 });
    const tight = buildStadium(data, STYLES.motera, { cityRadius: 200 });
    expect(triangles(tight.getObjectByName("buildings")!)).toBeLessThan(
      triangles(wide.getObjectByName("buildings")!),
    );
  });
});
