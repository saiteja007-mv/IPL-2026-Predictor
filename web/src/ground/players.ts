import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { Vec3 } from "./flight";

/** Players are drawn bigger than life so they read on a phone (stumps are too). */
export const PLAYER_SCALE = 4;

/** Where the striker stands; fielders face him and the fielder camera looks past him. */
export const STRIKER: Vec3 = [-2.6, 0, 9.4];

/** Angles in radians. Forward swings point toward the way the player faces. */
type Limb = { f: number; bend: number; s: number };
type Pose = {
  lean: number;
  legs: [Limb, Limb]; // left, right
  arms: [Limb, Limb];
  headYaw?: number;
};

const ready: Pose = {
  lean: 0.35,
  legs: [
    { f: 0.3, bend: 0.6, s: 0.12 },
    { f: 0.3, bend: 0.6, s: 0.12 },
  ],
  arms: [
    { f: 0.5, bend: 0.55, s: 0.14 },
    { f: 0.5, bend: 0.55, s: 0.14 },
  ],
};

export const POSES = {
  ready,
  keeper: {
    lean: 0.5,
    legs: [
      { f: 1.25, bend: 2.15, s: 0.3 },
      { f: 1.25, bend: 2.15, s: 0.3 },
    ],
    arms: [
      { f: 0.95, bend: 0.25, s: -0.05 },
      { f: 0.95, bend: 0.25, s: -0.05 },
    ],
  },
  slip: {
    lean: 0.75,
    legs: [
      { f: 0.4, bend: 0.65, s: 0.14 },
      { f: 0.4, bend: 0.65, s: 0.14 },
    ],
    arms: [
      { f: 0.55, bend: 0.4, s: 0.06 },
      { f: 0.55, bend: 0.4, s: 0.06 },
    ],
  },
  bowler: {
    lean: 0.15,
    legs: [
      { f: 0.55, bend: 0.15, s: 0.04 },
      { f: -0.45, bend: 0.75, s: 0.04 },
    ],
    arms: [
      { f: 1.5, bend: 0.1, s: 0.25 },
      { f: 2.95, bend: 0, s: 0.12 },
    ],
  },
  batter: {
    lean: 0.3,
    legs: [
      { f: 0.15, bend: 0.35, s: 0.16 },
      { f: 0.15, bend: 0.35, s: 0.16 },
    ],
    arms: [
      { f: 0.75, bend: 0.5, s: -0.3 },
      { f: 0.75, bend: 0.5, s: -0.3 },
    ],
    headYaw: 1.2,
  },
  standing: {
    lean: 0.05,
    legs: [
      { f: 0, bend: 0.05, s: 0.07 },
      { f: 0, bend: 0.05, s: 0.07 },
    ],
    arms: [
      { f: 0.12, bend: 0.25, s: 0.1 },
      { f: 0.12, bend: 0.25, s: 0.1 },
    ],
  },
} satisfies Record<string, Pose>;

export type PoseName = keyof typeof POSES;

export type Kit = {
  shirt: THREE.Material;
  trousers: THREE.Material;
  skin: THREE.Material;
  shoes: THREE.Material;
  /** Cap or helmet colour, and an umpire's hat. */
  head: THREE.Material;
  headwear: "cap" | "helmet" | "hat";
  bat?: THREE.Material;
};

const cap = (r: number, len: number) => new THREE.CapsuleGeometry(r, len, 1, 6);

/** A part hanging down from a joint: the joint is at y = 0, the part points down. */
function hang(len: number, r: number, m: THREE.Material) {
  const mesh = new THREE.Mesh(cap(r, len), m);
  mesh.position.y = -len / 2;
  return mesh;
}

/** Two segments from a joint (hip or shoulder); returns the end (ankle or wrist) for attachments. */
function limb(
  parent: THREE.Object3D,
  at: Vec3,
  side: 1 | -1,
  l: Limb,
  [len1, len2]: [number, number],
  [r1, r2]: [number, number],
  [m1, m2]: [THREE.Material, THREE.Material],
  bendForward: boolean,
) {
  const top = new THREE.Group();
  top.position.set(...at);
  top.rotation.set(-l.f, 0, side * l.s); // left is +x for a player facing +z
  top.add(hang(len1, r1, m1));
  const mid = new THREE.Group();
  mid.position.y = -len1;
  mid.rotation.x = bendForward ? -l.bend : l.bend; // elbows bend forward, knees back
  mid.add(hang(len2, r2, m2));
  const end = new THREE.Group();
  end.position.y = -len2;
  mid.add(end);
  top.add(mid);
  parent.add(top);
  return end;
}

/**
 * One low-poly cricketer in life-size metres, facing +z, feet on y = 0.
 * Parts are merged per material, so a player is a handful of draw calls.
 */
export function buildPlayer(pose: Pose, kit: Kit): THREE.Group {
  const rig = new THREE.Group();
  const hipY = 0.95;

  const pelvis = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.18, 0.22), kit.trousers);
  pelvis.position.y = hipY;
  rig.add(pelvis);

  for (const [i, side] of [[0, 1], [1, -1]] as const) {
    const ankle = limb(
      rig,
      [side * 0.1, hipY, 0],
      side,
      pose.legs[i],
      [0.46, 0.46],
      [0.085, 0.07],
      [kit.trousers, kit.trousers],
      false,
    );
    const shoe = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.08, 0.27), kit.shoes);
    shoe.position.set(0, -0.03, 0.06);
    ankle.add(shoe);
  }

  const torso = new THREE.Group();
  torso.position.y = hipY + 0.05;
  torso.rotation.x = pose.lean;
  rig.add(torso);
  const coat = kit.headwear === "hat"; // umpires: a longer white coat
  const chest = new THREE.Mesh(
    new THREE.CylinderGeometry(0.2, coat ? 0.21 : 0.16, coat ? 0.66 : 0.56, 7),
    kit.shirt,
  );
  chest.position.y = coat ? 0.24 : 0.28;
  torso.add(chest);

  const hands: THREE.Object3D[] = [];
  for (const [i, side] of [[0, 1], [1, -1]] as const) {
    const wrist = limb(
      torso,
      [side * 0.23, 0.5, 0],
      side,
      pose.arms[i],
      [0.3, 0.27],
      [0.055, 0.045],
      [kit.shirt, kit.skin],
      true,
    );
    const hand = new THREE.Mesh(new THREE.IcosahedronGeometry(0.055, 0), kit.skin);
    hand.position.y = -0.02;
    wrist.add(hand);
    hands.push(wrist);
  }

  const neck = new THREE.Group();
  neck.position.y = 0.56;
  neck.rotation.y = pose.headYaw ?? 0;
  torso.add(neck);
  const neckMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.055, 0.09, 6), kit.skin);
  neckMesh.position.y = 0.04;
  neck.add(neckMesh);
  const head = new THREE.Mesh(new THREE.IcosahedronGeometry(0.115, 1), kit.skin);
  head.position.y = 0.19;
  neck.add(head);
  if (kit.headwear === "helmet") {
    const shell = new THREE.Mesh(new THREE.SphereGeometry(0.14, 8, 5, 0, Math.PI * 2, 0, 1.75), kit.head);
    shell.position.set(0, 0.2, -0.01);
    neck.add(shell);
    const grille = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.1, 0.02), kit.shoes);
    grille.position.set(0, 0.15, 0.13);
    neck.add(grille);
  } else {
    const hat = kit.headwear === "hat";
    const crown = new THREE.Mesh(
      new THREE.CylinderGeometry(hat ? 0.11 : 0.115, 0.12, hat ? 0.1 : 0.07, 8),
      kit.head,
    );
    crown.position.y = 0.29;
    neck.add(crown);
    const brim = hat
      ? new THREE.Mesh(new THREE.CylinderGeometry(0.21, 0.21, 0.015, 10), kit.head)
      : new THREE.Mesh(new THREE.BoxGeometry(0.17, 0.015, 0.13), kit.head);
    brim.position.set(0, 0.26, hat ? 0 : 0.12);
    neck.add(brim);
  }

  rig.updateMatrixWorld(true);
  if (kit.bat) {
    // grounded beside the front foot, handle in the hands
    const h = new THREE.Vector3();
    hands[0].getWorldPosition(h);
    const len = Math.max(0.5, h.y);
    const bat = new THREE.Mesh(new THREE.BoxGeometry(0.1, len, 0.045), kit.bat);
    bat.position.set(h.x, len / 2, h.z + 0.04);
    bat.rotation.x = 0.12;
    rig.add(bat);
    rig.updateMatrixWorld(true);
  }

  // stand on the ground: drop the lowest point to y = 0
  const box = new THREE.Box3().setFromObject(rig);
  const out = mergeByMaterial(rig, -box.min.y);
  out.userData.top = box.max.y - box.min.y; // life-size metres: a keeper's crouch is lower
  return out;
}

/** Bake every part into one mesh per material, lifted by `dy`. */
function mergeByMaterial(rig: THREE.Object3D, dy: number): THREE.Group {
  const lift = new THREE.Matrix4().makeTranslation(0, dy, 0);
  const buckets = new Map<THREE.Material, THREE.BufferGeometry[]>();
  rig.traverse((o) => {
    const m = o as THREE.Mesh;
    if (!m.isMesh) return;
    const g = m.geometry.index ? m.geometry.toNonIndexed() : m.geometry.clone();
    g.deleteAttribute("uv"); // flat-shaded, untextured
    g.applyMatrix4(new THREE.Matrix4().multiplyMatrices(lift, m.matrixWorld));
    m.geometry.dispose();
    const mat = m.material as THREE.Material;
    buckets.set(mat, [...(buckets.get(mat) ?? []), g]);
  });
  const out = new THREE.Group();
  for (const [mat, parts] of buckets) {
    const merged = mergeGeometries(parts);
    for (const p of parts) p.dispose();
    const mesh = new THREE.Mesh(merged, mat);
    mesh.castShadow = true;
    mesh.raycast = () => {}; // taps go to the fielder's hit capsule
    out.add(mesh);
  }
  return out;
}

/**
 * Behind a fielder's right shoulder, just above his head (`top`, in scene
 * metres), looking at the striker's half of the pitch: what that fielder sees.
 */
export function fielderView(x: number, z: number, top = PLAYER_SCALE * 1.9): { pos: Vec3; look: Vec3 } {
  const look: Vec3 = [0, 1.6, 4];
  const dx = look[0] - x;
  const dz = look[2] - z;
  const d = Math.hypot(dx, dz) || 1;
  const [ux, uz] = [dx / d, dz / d];
  const [rx, rz] = [-uz, ux]; // right of the way he faces
  const back = PLAYER_SCALE * 2.7;
  const side = PLAYER_SCALE * 0.55;
  return {
    pos: [x - ux * back + rx * side, top + PLAYER_SCALE * 0.5, z - uz * back + rz * side],
    look,
  };
}
