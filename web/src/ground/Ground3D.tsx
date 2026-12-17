"use client";

import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from "react";
import type * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three/examples/jsm/controls/OrbitControls.js";
import {
  ballZ,
  buildStadium,
  cameraFor,
  disposeGroup,
  paintKits,
} from "./buildStadium";
import { XI_POS } from "./fieldSpots";
import {
  needsLaunch,
  retarget,
  startFlight,
  stepFlight,
  type Flight,
  type Vec3,
} from "./flight";
import { fielderView } from "./players";
import { ballSettled, frameDt, watchVisibility } from "./renderLoop";
import type { VenueStyle } from "./styles";
import type { VenueData } from "./venueData";

export type Ground3DProps = {
  venue: VenueData;
  style: VenueStyle;
  fieldingXI: string[];
  /** 0 is team 1's end, 1 is team 2's end. */
  ballT: number;
  fielderColor?: string;
  /** Batting team's primary colour, for the two batters. */
  battingColor?: string;
  onFielderTap?: (i: number) => void;
};

type Shown = { venue: VenueData; style: VenueStyle };

// The imperative camera work lives in plain functions: it mutates three.js
// objects every frame, which is the opposite of what React render code does.
type Rig = {
  shown: Shown;
  pending: Shown | null;
  flight: Flight | null;
  /** Where the camera looks now. */
  look: Vec3;
  /** The fielder whose view the camera is in (or heading to); null is the view from above. */
  view: number | null;
};
const ORIGIN: Vec3 = [0, 0, 0];
const VIEW_FLIGHT_S = 1.3;
type Camera = THREE.Camera;
type Controls = OrbitControlsImpl | null;

function setStatus(el: HTMLElement | null, key: string, flying: boolean) {
  if (!el) return;
  el.dataset.venue = key;
  el.dataset.flying = String(flying);
}

// OrbitControls sets touch-action: none, which turns every swipe over the
// canvas into an orbit and traps page scrolling on phones. Let the browser own
// vertical swipes; a horizontal drag still orbits.
function allowPageScroll(controls: Controls, canvas: HTMLElement) {
  for (const el of [controls?.domElement, canvas]) if (el) el.style.touchAction = "pan-y";
}

function jumpTo(camera: Camera, controls: Controls, rig: Rig, to: Vec3, look: Vec3) {
  camera.position.set(...to);
  camera.lookAt(...look);
  rig.look = look;
  controls?.target.set(...look);
  if (controls) controls.enabled = rig.view === null; // a fielder's view stays put
}

function launch(rig: Rig, camera: Camera, controls: Controls, next: Shown, nowS: number) {
  const to = cameraFor(next.venue);
  rig.pending = next;
  rig.view = null;
  rig.flight = rig.flight
    ? retarget(rig.flight, to, nowS, {}, 1.8)
    : startFlight(camera.position.toArray() as Vec3, to, nowS, 1.8, { lookFrom: rig.look });
  if (controls) controls.enabled = false;
}

/** Camera spot for a fielder's view, from where he stands in the built scene. */
function viewOf(group: THREE.Object3D, i: number) {
  const f = group.getObjectByName("fielders")?.children.find((c) => c.userData.i === i);
  return f ? fielderView(f.position.x, f.position.z, (f.userData.top as number) * f.scale.y) : null;
}

/** Send the camera into fielder `i`'s view (null: back up above); false if it stays put. */
function aim(
  rig: Rig,
  camera: Camera,
  controls: Controls,
  group: THREE.Object3D,
  i: number | null,
  reduced: boolean,
  el: HTMLElement | null,
): boolean {
  if (rig.pending || i === rig.view) return false; // mid-way to another venue, or already there
  const dest = i === null ? { pos: cameraFor(rig.shown.venue), look: ORIGIN } : viewOf(group, i);
  if (!dest) return false;
  rig.view = i;
  if (reduced) {
    rig.flight = null;
    jumpTo(camera, controls, rig, dest.pos, dest.look);
    return true;
  }
  const opts = { lookTo: dest.look, arc: 0 };
  const nowS = wallS();
  rig.flight = rig.flight
    ? retarget(rig.flight, dest.pos, nowS, opts, VIEW_FLIGHT_S)
    : startFlight(camera.position.toArray() as Vec3, dest.pos, nowS, VIEW_FLIGHT_S, {
        ...opts,
        lookFrom: rig.look,
      });
  if (controls) controls.enabled = false;
  setStatus(el, rig.shown.style.key, true);
  return true;
}

/** Advance the flight on the wall clock; returns the scene to swap in, if it is time. */
function advance(
  rig: Rig,
  camera: Camera,
  controls: Controls,
  nowS: number,
  el: HTMLElement | null,
): Shown | null {
  const f = rig.flight;
  if (!f) return null;
  const step = stepFlight(f, nowS);
  camera.position.set(...step.pos);
  camera.lookAt(...step.look);
  rig.look = step.look;
  let swap: Shown | null = null;
  if (step.swapNow && rig.pending) {
    swap = rig.shown = rig.pending;
  }
  if (step.done) {
    rig.flight = null;
    rig.pending = null;
    if (rig.view === null) {
      controls?.target.set(0, 0, 0);
      if (controls) controls.enabled = true;
    }
    setStatus(el, rig.shown.style.key, false);
  }
  return swap;
}

function rollBall(ball: THREE.Object3D, targetZ: number, k: number) {
  ball.position.z += (targetZ - ball.position.z) * k;
  ball.rotation.x -= (targetZ - ball.position.z) * 0.3;
}

// The canvas renders on demand, so r3f's clock stands still while idle. Flights use the wall clock.
const wallS = () => performance.now() / 1000;

function Scene({
  venue,
  style,
  ballT,
  fielderColor,
  battingColor,
  reduced,
  onView,
  goRef,
  statusRef,
  visibleRef,
  invalidateRef,
}: Omit<Ground3DProps, "fieldingXI" | "onFielderTap"> & {
  reduced: boolean;
  /** Told when the camera heads into a fielder's view (his index) or back up (null). */
  onView: (i: number | null) => void;
  /** Lets the parent send the camera to a fielder's view or back up. */
  goRef: RefObject<((i: number | null) => void) | null>;
  statusRef: RefObject<HTMLDivElement | null>;
  /** false while the canvas is scrolled off screen: no new frames are requested. */
  visibleRef: RefObject<boolean>;
  /** Lets the parent ask for a frame (when the canvas scrolls back into view). */
  invalidateRef: RefObject<(() => void) | null>;
}) {
  const camera = useThree((s) => s.camera);
  const controls = useThree((s) => s.controls) as Controls;
  const invalidate = useThree((s) => s.invalidate);
  const canvasEl = useThree((s) => s.gl.domElement);

  const rig = useRef<Rig>({
    shown: { venue, style },
    pending: null,
    flight: null,
    look: ORIGIN,
    view: null,
  });
  const onViewRef = useRef(onView);
  useEffect(() => {
    onViewRef.current = onView;
  });
  // The scene on screen: the new venue straight away under reduced motion,
  // otherwise only once the camera is halfway through its flight.
  const [flown, setFlown] = useState<Shown>({ venue, style });
  const sv = reduced ? venue : flown.venue;
  const ss = reduced ? style : flown.style;

  const group = useMemo(() => buildStadium(sv, ss), [sv, ss]);
  useEffect(() => () => disposeGroup(group), [group]);
  useEffect(() => {
    paintKits(group, fielderColor ?? "#ffffff", battingColor ?? "#1F2A44");
  }, [group, fielderColor, battingColor]);
  const ball = useMemo(() => group.getObjectByName("ball") ?? null, [group]);

  useEffect(() => {
    allowPageScroll(controls, canvasEl);
  }, [controls, canvasEl]);

  useEffect(() => {
    invalidateRef.current = invalidate;
    return () => {
      invalidateRef.current = null;
    };
  }, [invalidate, invalidateRef]);

  useEffect(() => {
    setStatus(statusRef.current, ss.key, rig.current.flight !== null);
  }, [ss, statusRef]);

  // A new venue: jump there under reduced motion, otherwise fly.
  useEffect(() => {
    const r = rig.current;
    if (!needsLaunch(r, venue, style)) return;
    if (r.view !== null) onViewRef.current(null);
    if (reduced) {
      r.shown = { venue, style };
      r.flight = r.pending = null;
      r.view = null;
      jumpTo(camera, controls, r, cameraFor(venue), ORIGIN);
      return;
    }
    launch(r, camera, controls, { venue, style }, wallS());
    setStatus(statusRef.current, r.shown.style.key, true);
  }, [venue, style, reduced, camera, controls, statusRef]);

  // Into a fielder's view, or back up to the view from above.
  const goTo = useCallback(
    (i: number | null) => {
      if (aim(rig.current, camera, controls, group, i, reduced, statusRef.current)) {
        onViewRef.current(i);
        invalidate();
      }
    },
    [group, reduced, camera, controls, invalidate, statusRef],
  );
  useEffect(() => {
    goRef.current = goTo;
    return () => {
      goRef.current = null;
    };
  }, [goTo, goRef]);

  // Anything that changes what is drawn asks for a frame; otherwise the canvas stays idle.
  useEffect(() => {
    invalidate();
  }, [invalidate, group, ballT, fielderColor, battingColor, venue, style, reduced]);

  useFrame((state, dt) => {
    const swap = advance(rig.current, camera, controls, wallS(), statusRef.current);
    if (swap) setFlown(swap);
    const targetZ = ballZ(ballT);
    if (ball) rollBall(ball, targetZ, reduced ? 1 : 1 - Math.exp(-frameDt(dt) * 3.7)); // ≈ 6% a frame at 60 fps
    // Keep drawing only while something is still moving (and the canvas can be seen).
    const moving = rig.current.flight !== null || (ball !== null && !ballSettled(ball.position.z, targetZ));
    if (moving && visibleRef.current) state.invalidate();
  });

  // A fielder: see what he sees. Anything else on the ground: back up above it.
  const tap = (e: ThreeEvent<MouseEvent>) => {
    if (e.delta > 6) return; // a drag, not a tap
    e.stopPropagation();
    let o: THREE.Object3D | null = e.object;
    while (o && o.userData.i === undefined) o = o.parent;
    goTo(o ? (o.userData.i as number) : null);
  };

  return (
    <>
      <color attach="background" args={[ss.sky]} />
      <fog attach="fog" args={["#CFE3F2", 500, 1400]} />
      <hemisphereLight args={["#EAF4FF", "#8A7F70", 1.15]} />
      <directionalLight
        color="#FFF4E0"
        intensity={1.8}
        position={[-180, 300, 140]}
        castShadow
        shadow-mapSize={[1024, 1024]}
        shadow-bias={-0.0006}
        shadow-normalBias={0.6}
        shadow-camera-left={-320}
        shadow-camera-right={320}
        shadow-camera-top={320}
        shadow-camera-bottom={-320}
        shadow-camera-near={10}
        shadow-camera-far={900}
      />
      <primitive object={group} onClick={tap} />
      <OrbitControls
        makeDefault
        enablePan={false}
        enableDamping
        minDistance={55}
        maxDistance={700}
        maxPolarAngle={1.32}
      />
    </>
  );
}

export function Ground3D({
  venue,
  style,
  fieldingXI,
  ballT,
  fielderColor,
  battingColor,
  onFielderTap,
}: Ground3DProps) {
  const statusRef = useRef<HTMLDivElement>(null);
  const goRef = useRef<((i: number | null) => void) | null>(null);
  const visibleRef = useRef(true);
  const invalidateRef = useRef<(() => void) | null>(null);
  const [tapped, setTapped] = useState<number | null>(null);
  const [reduced] = useState(
    () =>
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  );
  useEffect(() => {
    const el = statusRef.current;
    if (!el) return;
    return watchVisibility(el, (visible) => {
      visibleRef.current = visible;
      if (visible) invalidateRef.current?.(); // pick up a flight or roll that paused off screen
    });
  }, []);
  const initialCamera = useMemo(() => cameraFor(venue), []); // eslint-disable-line react-hooks/exhaustive-deps

  const caption =
    tapped !== null && fieldingXI[tapped]
      ? `${fieldingXI[tapped]}, ${XI_POS[tapped]}`
      : "Tap a fielder to see who it is.";

  return (
    <div className="flex flex-col gap-2">
      <div
        ref={statusRef}
        data-ground3d=""
        className="relative overflow-hidden rounded-2xl shadow-md"
      >
        <div aria-hidden="true" className="aspect-[344/330] max-h-[380px] w-full">
          <Canvas
            frameloop="demand"
            dpr={[1, 1.5]}
            shadows="soft"
            camera={{ position: initialCamera, fov: 42, near: 1, far: 4000 }}
            gl={{ antialias: true }}
            onPointerMissed={() => goRef.current?.(null)}
          >
            <Scene
              venue={venue}
              style={style}
              ballT={ballT}
              fielderColor={fielderColor}
              battingColor={battingColor}
              reduced={reduced}
              onView={(i) => {
                setTapped(i);
                if (i !== null) onFielderTap?.(i);
              }}
              goRef={goRef}
              statusRef={statusRef}
              visibleRef={visibleRef}
              invalidateRef={invalidateRef}
            />
          </Canvas>
        </div>
        {tapped !== null && (
          <button
            type="button"
            onClick={() => goRef.current?.(null)}
            className="absolute top-2 right-2 min-h-[44px] rounded-full bg-[#143524] px-4 text-sm font-bold text-white shadow-md focus-visible:outline-3 focus-visible:outline-offset-2 focus-visible:outline-white"
          >
            Back to overview
          </button>
        )}
        <p className="pointer-events-none absolute right-2 bottom-2 rounded bg-black/65 px-2 py-0.5 text-xs font-bold text-white">
          © OpenStreetMap contributors
        </p>
      </div>
      <p
        aria-live="polite"
        className="min-h-[44px] rounded-xl bg-[#143524]/90 px-4 py-2.5 text-sm font-bold text-white"
      >
        {caption}
      </p>
    </div>
  );
}
