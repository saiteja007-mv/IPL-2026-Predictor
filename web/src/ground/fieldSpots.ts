export const FIELD_SPOTS: ReadonlyArray<readonly [number, number]> = [
  [180, 282],
  [204, 292],
  [180, 100],
  [134, 72],
  [226, 72],
  [64, 168],
  [56, 236],
  [302, 226],
  [294, 140],
  [252, 338],
  [104, 338],
].map(([x, y]) => [(x - 180) / 165, (y - 190) / 175] as const);

export const XI_POS: readonly string[] = [
  "keeping",
  "slip",
  "bowling",
  "mid-off",
  "mid-on",
  "cover",
  "point",
  "square leg",
  "midwicket",
  "fine leg",
  "third man",
];
