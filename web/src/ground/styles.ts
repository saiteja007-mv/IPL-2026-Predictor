// Hand-set venue styling (from Google 3D reference). Shapes come from OSM.
// Angles: 0 = east, PI/2 = south, PI = west, 3PI/2 = north.

const PI = Math.PI;
const E = 0;
const S_ = PI / 2;
const W = PI;
const N = (3 * PI) / 2;
const DIAG = [PI / 4, (3 * PI) / 4, (5 * PI) / 4, (7 * PI) / 4];

type Rand = () => number;
export type AngleRange = [number, number];

export type Tier = {
  t0: number;
  t1: number;
  y0: number;
  y1: number;
  seat: string | string[];
};

export type Roof = {
  style: "petals" | "solid";
  t0: number;
  y0: number;
  y1: number;
  sag: number;
  count?: number;
  ranges?: AngleRange[];
  color?: string;
  colors?: string[];
  seams?: boolean;
};

export type Pavilion = {
  a: number;
  h: number;
  w: number;
  color: string;
  gap?: boolean;
  glass?: boolean;
};

export type VenueStyle = {
  key: string;
  short: string;
  label: string;
  sky: string;
  ground: string;
  cityColors: [string, string];
  road: string;
  defaultH: (r: Rand) => number;
  tiers: Tier[];
  wallH: number;
  wallColor: string;
  roofs: Roof[];
  bandColor?: string;
  plaza?: boolean;
  /** Wider pitch square with its own pad (Narendra Modi). */
  wideSquare?: boolean;
  pavilions?: Pavilion[];
  towers?: { angles: number[]; h: number };
  cores?: { angles: number[]; r: number; h: number };
  mountains?: boolean;
  /** Seed for the deterministic building colours and heights. */
  seed: number;
};

type Base = Pick<VenueStyle, "ground" | "cityColors" | "road" | "defaultH">;

const URBAN: Base = {
  ground: "#B5ADA1",
  cityColors: ["#ECE4D5", "#B7B0A6"],
  road: "#7E848C",
  defaultH: (r) => 12 + r() * 20,
};
const LEAFY: Base = {
  ground: "#8E9A72",
  cityColors: ["#E6DED0", "#B2AA9E"],
  road: "#7E848C",
  defaultH: (r) => 9 + r() * 14,
};
const OPEN: Base = {
  ground: "#CDBE9C",
  cityColors: ["#DCCDB6", "#A8957C"],
  road: "#8A8178",
  defaultH: (r) => 6 + r() * 6,
};

type Def = Omit<VenueStyle, "key" | "seed"> & { seed?: number };

const DEFS: Record<string, Def> = {
  wankhede: {
    ...URBAN,
    short: "Wankhede",
    label: "Wankhede, Mumbai",
    sky: "#BFD9EE",
    defaultH: (r) => 14 + r() * 22,
    seed: 7,
    tiers: [
      { t0: 0, t1: 0.55, y0: 1.5, y1: 14, seat: "#D5DAE0" },
      { t0: 0.6, t1: 0.94, y0: 16, y1: 26, seat: "#C3CAD3" },
    ],
    wallH: 31,
    wallColor: "#E7E4DD",
    roofs: [{ style: "petals", count: 26, t0: 0.22, y0: 27, y1: 33, sag: -2.5 }],
  },
  chepauk: {
    ...URBAN,
    short: "Chepauk",
    label: "Chepauk, Chennai",
    sky: "#C3DBEC",
    tiers: [
      { t0: 0, t1: 0.55, y0: 1.5, y1: 13, seat: "#E3C04A" },
      { t0: 0.6, t1: 0.94, y0: 15, y1: 24, seat: "#D4B03E" },
    ],
    wallH: 27,
    wallColor: "#E9E5DC",
    roofs: [{ style: "petals", count: 16, t0: 0.12, y0: 24, y1: 32, sag: -4 }],
  },
  chinnaswamy: {
    ...LEAFY,
    short: "Chinnaswamy",
    label: "Chinnaswamy, Bengaluru",
    sky: "#C2D9E9",
    tiers: [
      { t0: 0, t1: 0.6, y0: 1.5, y1: 16, seat: "#8E9BB0" },
      { t0: 0.64, t1: 0.95, y0: 18, y1: 28, seat: "#7D8AA0" },
    ],
    wallH: 28,
    wallColor: "#D9D6CF",
    roofs: [
      {
        style: "solid",
        ranges: [[0.55 * PI, 1.45 * PI]],
        t0: 0.1,
        y0: 30,
        y1: 31,
        sag: 0,
        color: "#F2F2EE",
      },
    ],
    towers: { angles: [0.25, 1.1, 2.0, 3.3, 4.3, 5.4], h: 58 },
  },
  eden: {
    ...LEAFY,
    short: "Eden Gardens",
    label: "Eden Gardens, Kolkata",
    sky: "#C9DCE8",
    tiers: [
      { t0: 0, t1: 0.5, y0: 2, y1: 18, seat: "#C9D3DF" },
      { t0: 0.55, t1: 0.95, y0: 21, y1: 38, seat: "#B7C3D2" },
    ],
    wallH: 40,
    wallColor: "#E3E0D8",
    roofs: [
      {
        style: "solid",
        ranges: [[-0.55, 2.25]],
        t0: 0.3,
        y0: 41,
        y1: 44,
        sag: -1.5,
        color: "#F1F1EC",
      },
    ],
    towers: { angles: [3.4, 4.2, 5.0], h: 62 },
  },
  kotla: {
    ...URBAN,
    short: "Arun Jaitley",
    label: "Arun Jaitley, Delhi",
    sky: "#CBD8E2",
    tiers: [
      {
        t0: 0,
        t1: 0.6,
        y0: 1.5,
        y1: 14,
        seat: [...Array<string>(11).fill("#4E8F7A"), "#B8433A"],
      },
      { t0: 0.64, t1: 0.95, y0: 16, y1: 26, seat: "#3F7C69" },
    ],
    wallH: 26,
    wallColor: "#D8D3C8",
    roofs: [
      {
        style: "solid",
        ranges: [[0.15, 0.95]],
        t0: 0.3,
        y0: 27,
        y1: 29,
        sag: 0,
        color: "#F2F2EE",
      },
    ],
    towers: { angles: DIAG, h: 56 },
  },
  uppal: {
    ...OPEN,
    short: "Uppal",
    label: "Uppal, Hyderabad",
    sky: "#C6DCEB",
    tiers: [
      { t0: 0, t1: 0.5, y0: 1.5, y1: 16, seat: "#8E3A40" },
      { t0: 0.55, t1: 0.93, y0: 19, y1: 34, seat: "#7E3036" },
    ],
    wallH: 36,
    wallColor: "#E9E6DF",
    roofs: [
      {
        style: "petals",
        count: 44,
        ranges: [[-0.85 * PI, 0.85 * PI]],
        t0: 0.3,
        y0: 36,
        y1: 40,
        sag: -2,
      },
    ],
  },
  sms: {
    ...OPEN,
    short: "Sawai Mansingh",
    label: "Sawai Mansingh, Jaipur",
    sky: "#CADCE6",
    tiers: [{ t0: 0, t1: 0.8, y0: 1.2, y1: 11, seat: "#C98F7E" }],
    wallH: 12,
    wallColor: "#E2C9B8",
    roofs: [],
    pavilions: [{ a: W, h: 18, w: 70, color: "#EFECE6" }],
    towers: { angles: DIAG, h: 52 },
  },
  mullanpur: {
    ...OPEN,
    short: "Mullanpur",
    label: "Mullanpur, New Chandigarh",
    sky: "#C8DCEA",
    tiers: [
      { t0: 0, t1: 0.45, y0: 2, y1: 16, seat: "#B5443A" },
      { t0: 0.5, t1: 0.93, y0: 19, y1: 36, seat: "#E9E6E1" },
    ],
    wallH: 38,
    wallColor: "#E5E2DB",
    roofs: [
      { style: "solid", t0: 0.72, y0: 40, y1: 42, sag: 0, color: "#4A5058" },
    ],
    cores: { angles: DIAG, r: 10, h: 44 },
  },
  ekana: {
    ...OPEN,
    short: "Ekana",
    label: "Ekana, Lucknow",
    sky: "#C8DCEA",
    tiers: [
      { t0: 0, t1: 0.5, y0: 2, y1: 18, seat: "#8DA6C1" },
      { t0: 0.55, t1: 0.93, y0: 21, y1: 36, seat: "#7C95B1" },
    ],
    wallH: 38,
    wallColor: "#ECEAE5",
    roofs: [
      {
        style: "petals",
        count: 60,
        colors: ["#EEF2F5", "#8FB6D6"],
        t0: 0.25,
        y0: 38,
        y1: 44,
        sag: -2,
      },
    ],
    cores: { angles: DIAG, r: 9, h: 46 },
  },
  motera: {
    ...OPEN,
    short: "Narendra Modi",
    label: "Narendra Modi, Ahmedabad",
    sky: "#C6DCEB",
    tiers: [
      { t0: 0, t1: 0.5, y0: 2, y1: 22, seat: "#D9824B" },
      { t0: 0.56, t1: 0.92, y0: 27, y1: 47, seat: "#C66F3F" },
    ],
    bandColor: "#3A4250",
    wallH: 50,
    wallColor: "#F1F0EC",
    plaza: true,
    wideSquare: true,
    roofs: [
      {
        style: "solid",
        t0: 0.45,
        y0: 50,
        y1: 55,
        sag: -3,
        color: "#F4F5F3",
        seams: true,
      },
    ],
    pavilions: [E, S_, W, N].map((a) => ({
      a,
      h: 52,
      w: 38,
      color: "#6E747C",
      gap: true,
      glass: true,
    })),
  },
  dharamsala: {
    ...LEAFY,
    short: "Dharamsala",
    label: "Dharamsala",
    sky: "#BFD6E8",
    ground: "#7D8B5E",
    defaultH: (r) => 6 + r() * 8,
    tiers: [
      {
        t0: 0,
        t1: 0.75,
        y0: 1,
        y1: 9,
        seat: ["#E8C33C", "#3E7CC2", "#D9473A"],
      },
    ],
    wallH: 10,
    wallColor: "#D9CFC0",
    roofs: [],
    pavilions: [N, 1.2 * PI, 0.3 * PI].map((a) => ({
      a,
      h: 13,
      w: 46,
      color: "#D9542F",
    })),
    towers: { angles: DIAG, h: 48 },
    mountains: true,
  },
  guwahati: {
    ...URBAN,
    short: "Guwahati",
    label: "Barsapara, Guwahati",
    sky: "#C3D9E6",
    defaultH: (r) => 8 + r() * 14,
    tiers: [
      { t0: 0, t1: 0.55, y0: 1.5, y1: 14, seat: "#E0B341" },
      { t0: 0.6, t1: 0.94, y0: 16, y1: 24, seat: "#D19F33" },
    ],
    wallH: 27,
    wallColor: "#E6E2DA",
    roofs: [{ style: "petals", count: 30, t0: 0.3, y0: 25, y1: 30, sag: -2.5 }],
  },
  vizag: {
    ...URBAN,
    short: "Visakhapatnam",
    label: "ACA-VDCA, Visakhapatnam",
    sky: "#C0DAEC",
    defaultH: (r) => 9 + r() * 14,
    tiers: [
      { t0: 0, t1: 0.55, y0: 1.5, y1: 14, seat: "#A9C0D8" },
      { t0: 0.6, t1: 0.94, y0: 16, y1: 26, seat: "#97B0CA" },
    ],
    wallH: 29,
    wallColor: "#E8E5DE",
    roofs: [
      {
        style: "solid",
        ranges: [[0.75 * PI, 2.2 * PI]],
        t0: 0.2,
        y0: 30,
        y1: 33,
        sag: -1.5,
        color: "#F3F3EF",
      },
      {
        style: "solid",
        ranges: [[0.25 * PI, 0.75 * PI]],
        t0: 0.15,
        y0: 28,
        y1: 30,
        sag: 0,
        color: "#EBC9A8",
      },
    ],
  },
  raipur: {
    ...OPEN,
    short: "Raipur",
    label: "Shaheed Veer Narayan Singh, Raipur",
    sky: "#C8DCE8",
    tiers: [
      { t0: 0, t1: 0.48, y0: 2, y1: 18, seat: "#4F6D9A" },
      { t0: 0.53, t1: 0.92, y0: 22, y1: 40, seat: "#425E88" },
    ],
    wallH: 42,
    wallColor: "#DEDBD4",
    roofs: [
      { style: "solid", t0: 0.45, y0: 43, y1: 47, sag: -1.5, color: "#5A6068" },
    ],
    cores: {
      angles: [0, 1, 2, 3, 4, 5, 6, 7].map((i) => (i * PI) / 4 + PI / 8),
      r: 7,
      h: 44,
    },
  },
};

/** Venue keys in the prototype's display order. */
export const VENUE_KEYS = Object.keys(DEFS);

export const STYLES: Record<string, VenueStyle> = Object.fromEntries(
  Object.entries(DEFS).map(([key, d]) => [key, { seed: 11, ...d, key }]),
);
