import { Suspense, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { ContactShadows, Edges, Environment, Lightformer, Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { ConceptEV } from "@/components/cabin/ConceptEV";
import { BATTERY_MODULE_TEMPS, type ChassisMode, type ChassisSystemId } from "@/lib/chassis";

type Tokens = {
  background: string;
  card: string;
  panel: string;
  border: string;
  foreground: string;
  cyan: string;
  ember: string;
  volt: string;
  vehiclePaint: string;
  vehicleGlass: string;
  vehicleTrim: string;
  studioLight: string;
};

type SceneProps = {
  selected: ChassisSystemId;
  onSelect: (id: ChassisSystemId) => void;
  mode: ChassisMode;
  onReady: () => void;
  /** Live battery temperature (C) from /api/stream driving the thermal overlay (issue #17 B5). */
  batteryTempC?: number | null;
  /** Live thermal alarm flag from /api/stream. */
  alarm?: boolean;
};

type Vec3 = [number, number, number];
type CalloutDefinition = { id: ChassisSystemId; label: string; anchor: Vec3; position: Vec3; warning: boolean };

const CALLOUTS: CalloutDefinition[] = [
  { id: "battery", label: "Battery", anchor: [0.35, 0.55, 0.1], position: [1.8, 2.2, 0.15], warning: false },
  { id: "front-drive", label: "Front motor", anchor: [0, 0.7, 1.28], position: [-1.9, 2, 1.75], warning: false },
  { id: "rear-drive", label: "Rear motor", anchor: [0, 0.65, -1.02], position: [2, 0.85, -1.6], warning: false },
  { id: "tyres", label: "Rear tyre · 214 kPa", anchor: [-0.85, 0.54, -1], position: [-1.3, 1.1, -1.4], warning: true },
  { id: "suspension", label: "Suspension", anchor: [-0.84, 0.65, 1.3], position: [-1.9, 0.45, 0.65], warning: false },
];

function useThemeTokens(): Tokens | null {
  const [tokens, setTokens] = useState<Tokens | null>(null);

  useEffect(() => {
    const styles = getComputedStyle(document.documentElement);
    const canvas = document.createElement("canvas");
    canvas.width = 1;
    canvas.height = 1;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    if (!context) return;

    const read = (name: string) => {
      context.clearRect(0, 0, 1, 1);
      context.fillStyle = styles.getPropertyValue(name).trim();
      context.fillRect(0, 0, 1, 1);
      const pixel = context.getImageData(0, 0, 1, 1).data;
      return `rgb(${pixel[0] ?? 0}, ${pixel[1] ?? 0}, ${pixel[2] ?? 0})`;
    };

    setTokens({
      background: read("--background"),
      card: read("--card"),
      panel: read("--panel"),
      border: read("--border"),
      foreground: read("--foreground"),
      cyan: read("--cyan"),
      ember: read("--ember"),
      volt: read("--volt"),
      vehiclePaint: read("--vehicle-paint"),
      vehicleGlass: read("--vehicle-glass"),
      vehicleTrim: read("--vehicle-trim"),
      studioLight: read("--studio-light"),
    });
  }, []);

  return tokens;
}

function BatteryPack({ tokens, mode, selected, onSelect }: { tokens: Tokens; mode: ChassisMode; selected: ChassisSystemId; onSelect: (id: ChassisSystemId) => void }) {
  const mesh = useRef<THREE.InstancedMesh>(null);
  const count = BATTERY_MODULE_TEMPS.length;

  useLayoutEffect(() => {
    if (!mesh.current) return;
    const matrix = new THREE.Matrix4();
    const cyan = new THREE.Color(tokens.cyan);
    const volt = new THREE.Color(tokens.volt);
    const ember = new THREE.Color(tokens.ember);
    const border = new THREE.Color(tokens.border);
    BATTERY_MODULE_TEMPS.forEach((temp, index) => {
      const column = index % 3;
      const row = Math.floor(index / 3);
      matrix.makeTranslation((column - 1) * 0.39, 0.47, (row - 1.5) * 0.43 + 0.12);
      mesh.current?.setMatrixAt(index, matrix);
      const color = mode === "thermal" ? (temp >= 32 ? ember : volt) : border.clone().lerp(cyan, selected === "battery" ? 0.72 : 0.3);
      mesh.current?.setColorAt(index, color);
    });
    mesh.current.instanceMatrix.needsUpdate = true;
    if (mesh.current.instanceColor) mesh.current.instanceColor.needsUpdate = true;
  }, [tokens, mode, selected]);

  return (
    <group onClick={(event) => { event.stopPropagation(); onSelect("battery"); }}>
      <instancedMesh ref={mesh} args={[undefined, undefined, count]}>
        <boxGeometry args={[0.34, 0.15, 0.37]} />
        {mode === "thermal" ? <meshBasicMaterial toneMapped={false} /> : <meshStandardMaterial metalness={0.55} roughness={0.34} emissive={tokens.cyan} emissiveIntensity={0.1} />}
      </instancedMesh>
      <mesh position={[0, 0.47, 0.12]}>
        <boxGeometry args={[1.25, 0.23, 1.85]} />
        <meshBasicMaterial transparent opacity={0} depthWrite={false} />
        <Edges color={selected === "battery" ? tokens.cyan : tokens.border} />
      </mesh>
    </group>
  );
}

function DriveUnit({ id, z, tokens, selected, onSelect }: { id: "front-drive" | "rear-drive"; z: number; tokens: Tokens; selected: ChassisSystemId; onSelect: (id: ChassisSystemId) => void }) {
  const active = selected === id;
  return (
    <group position={[0, 0.57, z]} onClick={(event) => { event.stopPropagation(); onSelect(id); }}>
      <mesh rotation={[0, 0, Math.PI / 2]}>
        <cylinderGeometry args={[0.22, 0.22, 0.76, 20]} />
        <meshStandardMaterial color={active ? tokens.cyan : tokens.border} metalness={0.85} roughness={0.24} emissive={tokens.cyan} emissiveIntensity={active ? 0.5 : 0.12} />
      </mesh>
      <mesh position={[0, 0.22, 0]}>
        <boxGeometry args={[0.52, 0.13, 0.4]} />
        <meshStandardMaterial color={tokens.panel} metalness={0.75} roughness={0.3} emissive={tokens.cyan} emissiveIntensity={active ? 0.35 : 0.05} />
        <Edges color={active ? tokens.cyan : tokens.border} />
      </mesh>
    </group>
  );
}

function Suspension({ tokens, selected, onSelect }: { tokens: Tokens; selected: ChassisSystemId; onSelect: (id: ChassisSystemId) => void }) {
  const corners = [
    { x: 0.84, z: 1.3 },
    { x: -0.84, z: 1.3 },
    { x: 0.84, z: -1 },
    { x: -0.84, z: -1 },
  ];
  const color = selected === "suspension" ? tokens.cyan : tokens.border;
  return (
    <group onClick={(event) => { event.stopPropagation(); onSelect("suspension"); }}>
      {corners.map(({ x, z }) => {
        const inner: [number, number, number] = [x * 0.58, 0.83, z];
        const outer: [number, number, number] = [x, 0.53, z];
        const spring = Array.from({ length: 33 }, (_, index) => {
          const t = index / 32;
          return new THREE.Vector3(
            THREE.MathUtils.lerp(inner[0], outer[0], t) + Math.sin(t * Math.PI * 12) * 0.045,
            THREE.MathUtils.lerp(inner[1], outer[1], t),
            z + Math.cos(t * Math.PI * 12) * 0.045,
          );
        });
        return (
          <group key={`${x}-${z}`}>
            <Line points={[inner, outer]} color={color} lineWidth={1.2} />
            <Line points={spring} color={color} lineWidth={1} />
          </group>
        );
      })}
    </group>
  );
}

function TyreSensor({ tokens, selected, onSelect }: { tokens: Tokens; selected: ChassisSystemId; onSelect: (id: ChassisSystemId) => void }) {
  const active = selected === "tyres";
  return (
    <group position={[-0.85, 0.54, -1]} onClick={(event) => { event.stopPropagation(); onSelect("tyres"); }}>
      <mesh rotation={[0, 0, Math.PI / 2]}>
        <torusGeometry args={[0.32, 0.025, 8, 40]} />
        <meshBasicMaterial color={tokens.ember} transparent opacity={active ? 1 : 0.65} />
      </mesh>
    </group>
  );
}

function Callout({ id, anchor, position, warning, tokens, selected }: { id: ChassisSystemId; anchor: Vec3; position: Vec3; warning: boolean; tokens: Tokens; selected: ChassisSystemId }) {
  const active = selected === id;
  const color = warning ? tokens.ember : active ? tokens.cyan : tokens.border;
  return (
    <group>
      <Line points={[anchor, position]} color={color} lineWidth={active ? 1.4 : 0.7} transparent opacity={active ? 0.9 : 0.5} />
      <mesh position={anchor}>
        <sphereGeometry args={[active ? 0.045 : 0.03, 10, 10]} />
        <meshBasicMaterial color={color} />
      </mesh>
    </group>
  );
}

function ResponsiveCamera() {
  const camera = useThree((state) => state.camera);
  const width = useThree((state) => state.size.width);

  useEffect(() => {
    const scale = width < 640 ? 1.45 : width < 900 ? 1.12 : 1;
    camera.position.set(5.2 * scale, 2.55 * scale, 6.2 * scale);
    if (camera instanceof THREE.PerspectiveCamera) {
      camera.fov = width < 640 ? 42 : 38;
      camera.updateProjectionMatrix();
    }
  }, [camera, width]);

  return null;
}

function ReadySignal({ onReady }: { onReady: () => void }) {
  const frames = useRef(0);
  useFrame(() => {
    frames.current += 1;
    if (frames.current === 3) onReady();
  });
  return null;
}

function CalloutProjector({ overlayRef }: { overlayRef: { current: HTMLDivElement | null } }) {
  const vectors = useMemo(() => CALLOUTS.map((callout) => new THREE.Vector3(...callout.position)), []);

  useFrame(({ camera, size }) => {
    CALLOUTS.forEach((callout, index) => {
      const element = overlayRef.current?.querySelector<HTMLElement>(`[data-chassis-callout="${callout.id}"]`);
      const vector = vectors[index];
      if (!element || !vector) return;
      const projected = vector.clone().project(camera);
      const x = (projected.x * 0.5 + 0.5) * size.width;
      const y = (-projected.y * 0.5 + 0.5) * size.height;
      element.style.transform = `translate3d(${x}px, ${y}px, 0) translate(-50%, -50%)`;
      element.style.visibility = projected.z > 1 ? "hidden" : "visible";
    });
  });

  return null;
}

function Scene({ tokens, selected, onSelect, mode, onReady, batteryTempC, alarm }: SceneProps & { tokens: Tokens }) {
  return (
    <>
      <ambientLight intensity={0.62} />
      <directionalLight position={[4, 7, 5]} intensity={3.2} color={tokens.studioLight} />
      <spotLight position={[-4, 5, 3]} intensity={45} angle={0.5} penumbra={1} color={tokens.studioLight} />
      <Environment resolution={128}>
        <Lightformer intensity={3.4} position={[0, 5, 0]} scale={[10, 10, 1]} color={tokens.studioLight} />
        <Lightformer intensity={2.4} color={tokens.studioLight} position={[-4, 2, -1]} rotation-y={Math.PI / 2} scale={[12, 2, 1]} />
        <Lightformer intensity={2.2} color={tokens.volt} position={[4, 1, 2]} rotation-y={-Math.PI / 2} scale={[9, 0.7, 1]} />
        <Lightformer intensity={1.4} color={tokens.studioLight} position={[0, 1, -5]} scale={[8, 2, 1]} />
      </Environment>

      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.035, 0]}>
        <planeGeometry args={[30, 30]} />
        <meshBasicMaterial color={tokens.card} toneMapped={false} />
      </mesh>
      <ContactShadows position={[0, -0.015, 0]} opacity={0.42} scale={9} blur={2.8} far={3.8} resolution={512} frames={50} color={tokens.foreground} />
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.025, 0]}>
        <ringGeometry args={[2.72, 2.735, 128]} />
        <meshBasicMaterial color={tokens.border} transparent opacity={0.65} side={THREE.DoubleSide} />
      </mesh>

      <Suspense fallback={null}>
        <ConceptEV tokens={tokens} mode={mode} selected={selected} batteryTempC={batteryTempC} alarm={alarm} />
        <ReadySignal onReady={onReady} />
      </Suspense>
      {mode !== "systems" && <>
        <BatteryPack tokens={tokens} mode={mode} selected={selected} onSelect={onSelect} />
        <DriveUnit id="front-drive" z={1.28} tokens={tokens} selected={selected} onSelect={onSelect} />
        <DriveUnit id="rear-drive" z={-1.02} tokens={tokens} selected={selected} onSelect={onSelect} />
        <Suspension tokens={tokens} selected={selected} onSelect={onSelect} />
        <TyreSensor tokens={tokens} selected={selected} onSelect={onSelect} />
      </>}

      {mode !== "systems" && CALLOUTS.map((callout) => <Callout key={callout.id} {...callout} tokens={tokens} selected={selected} />)}

      <OrbitControls makeDefault target={[0, 0.72, 0]} enablePan={false} enableDamping dampingFactor={0.08} minDistance={5.2} maxDistance={10} minPolarAngle={0.42} maxPolarAngle={1.35} rotateSpeed={0.55} zoomSpeed={0.7} />
    </>
  );
}

export function ChassisScene(props: SceneProps) {
  const tokens = useThemeTokens();
  const overlayRef = useRef<HTMLDivElement>(null);
  const [ready, setReady] = useState(false);
  if (!tokens) return <div className="absolute inset-0 animate-pulse bg-panel" />;
  return (
    <div className="absolute inset-0" data-scene-ready={ready ? "true" : undefined}>
      <Canvas
        className="absolute inset-0"
        camera={{ position: [5.2, 2.55, 6.2], fov: 36, near: 0.1, far: 60 }}
        dpr={[1, 1.5]}
        gl={{ antialias: true, alpha: true, powerPreference: "high-performance" }}
        onCreated={({ gl }) => gl.setClearColor(new THREE.Color(tokens.background), 0)}
      >
        <ResponsiveCamera />
        <CalloutProjector overlayRef={overlayRef} />
        <Scene {...props} tokens={tokens} onReady={() => { setReady(true); props.onReady(); }} />
      </Canvas>
      <div ref={overlayRef} className={`pointer-events-none absolute inset-0 z-10 ${props.mode === "systems" ? "hidden" : "hidden md:block"}`}>
        {CALLOUTS.map((callout) => {
          const active = props.selected === callout.id;
          return (
            <button
              key={callout.id}
              data-chassis-callout={callout.id}
              onClick={() => props.onSelect(callout.id)}
              className={`pointer-events-auto absolute left-0 top-0 whitespace-nowrap rounded-full border bg-card/90 px-3 py-1 text-left text-xs shadow-soft backdrop-blur-md transition-colors ${callout.warning ? "border-ember text-ember" : active ? "border-foreground bg-foreground text-background" : "border-border text-muted-foreground hover:border-cyan hover:text-cyan"}`}
            >
              {callout.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}