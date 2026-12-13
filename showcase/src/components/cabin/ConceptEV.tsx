import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import type { ChassisMode, ChassisSystemId } from "@/lib/chassis";

/** Thermal overlay gradient anchors: cool cyan -> hot ember (project palette). */
const _cool = new THREE.Color("#22d3ee");
const _hot = new THREE.Color("#f59e0b");

export type ConceptEVTokens = {
  vehiclePaint: string;
  vehicleGlass: string;
  vehicleTrim: string;
  foreground: string;
  border: string;
  volt: string;
  ember: string;
};

/**
 * Self-contained procedural 3D EV fastback silhouette (4.4 m normalized length).
 * Aligned with ChassisScene coordinates: +Z is front nose (front-drive z=+1.28),
 * -Z is fastback rear tail (rear-drive z=-1.02). Zero external asset fetches.
 */
function buildProceduralEV(materials: {
  paint: THREE.MeshPhysicalMaterial;
  glass: THREE.MeshPhysicalMaterial;
  trim: THREE.MeshStandardMaterial;
  tyre: THREE.MeshStandardMaterial;
  headlights: THREE.MeshStandardMaterial;
  tailLights: THREE.MeshStandardMaterial;
  heat: THREE.MeshStandardMaterial;
}): THREE.Group {
  const car = new THREE.Group();

  // Lower sculpted EV fastback body: +x in 2D shape becomes +z (front) after rotateY(-PI/2)
  const bodyShape = new THREE.Shape();
  bodyShape.moveTo(-2.12, 0.28); // rear diffuser bottom
  bodyShape.lineTo(2.08, 0.24); // front splitter bottom
  bodyShape.quadraticCurveTo(2.22, 0.36, 2.12, 0.56); // aerodynamic nose
  bodyShape.quadraticCurveTo(1.72, 0.72, 1.08, 0.78); // low hood slope
  bodyShape.lineTo(-1.35, 0.86); // beltline rising slightly to rear haunch
  bodyShape.quadraticCurveTo(-1.98, 0.84, -2.16, 0.66); // Kammback tail lip
  bodyShape.lineTo(-2.12, 0.28);
  bodyShape.closePath();

  const bodyGeo = new THREE.ExtrudeGeometry(bodyShape, {
    depth: 1.72,
    bevelEnabled: true,
    bevelThickness: 0.11,
    bevelSize: 0.08,
    bevelSegments: 6,
  });
  bodyGeo.translate(0, 0, -0.86);
  bodyGeo.rotateY(-Math.PI / 2);
  const lowerBody = new THREE.Mesh(bodyGeo, materials.paint);
  lowerBody.castShadow = true;
  lowerBody.receiveShadow = true;
  car.add(lowerBody);

  // Sleek tapered glass greenhouse canopy (smooth fastback roofline, no floating slab)
  const cabinShape = new THREE.Shape();
  cabinShape.moveTo(-1.58, 0.83); // rear fastback tail meet
  cabinShape.lineTo(0.96, 0.77); // windshield base
  cabinShape.quadraticCurveTo(0.46, 1.21, 0.02, 1.27); // raked windshield to apex
  cabinShape.lineTo(-0.56, 1.26); // sleek roof crown
  cabinShape.quadraticCurveTo(-1.12, 1.18, -1.58, 0.83); // fastback rear glass slope
  cabinShape.closePath();

  const cabinGeo = new THREE.ExtrudeGeometry(cabinShape, {
    depth: 1.34,
    bevelEnabled: true,
    bevelThickness: 0.09,
    bevelSize: 0.06,
    bevelSegments: 6,
  });
  cabinGeo.translate(0, 0, -0.67);
  cabinGeo.rotateY(-Math.PI / 2);
  const canopy = new THREE.Mesh(cabinGeo, materials.glass);
  canopy.castShadow = true;
  car.add(canopy);

  // Underbody aero sill & skateboard tray trim
  const sill = new THREE.Mesh(new THREE.BoxGeometry(1.82, 0.08, 4.08), materials.trim);
  sill.position.set(0, 0.22, -0.02);
  car.add(sill);

  // Signature EV LED lightbars: volt headlights at front (+Z), ember taillights at rear (-Z)
  const frontBar = new THREE.Mesh(new THREE.BoxGeometry(1.56, 0.048, 0.05), materials.headlights);
  frontBar.position.set(0, 0.51, 2.19);
  car.add(frontBar);

  const rearBar = new THREE.Mesh(new THREE.BoxGeometry(1.62, 0.052, 0.05), materials.tailLights);
  rearBar.position.set(0, 0.72, -2.18);
  car.add(rearBar);

  // Four wheels + multi-tone alloy hubs aligned with drive axles (front z=+1.28, rear z=-1.18)
  const wheelCoords: [number, number][] = [
    [-0.93, 1.28],
    [0.93, 1.28],
    [-0.93, -1.18],
    [0.93, -1.18],
  ];
  const tyreGeo = new THREE.CylinderGeometry(0.35, 0.35, 0.25, 32);
  tyreGeo.rotateZ(Math.PI / 2);
  const rimGeo = new THREE.CylinderGeometry(0.23, 0.23, 0.265, 20);
  rimGeo.rotateZ(Math.PI / 2);

  for (const [x, z] of wheelCoords) {
    const wheel = new THREE.Group();
    wheel.position.set(x, 0.35, z);
    const tyreMesh = new THREE.Mesh(tyreGeo, materials.tyre);
    tyreMesh.castShadow = true;
    const rimMesh = new THREE.Mesh(rimGeo, materials.trim);
    wheel.add(tyreMesh, rimMesh);
    car.add(wheel);
  }

  // Floor battery pack: the live thermal overlay surface (tinted from /api/stream battery_temp_c).
  const packGeo = new THREE.BoxGeometry(1.44, 0.16, 2.6);
  packGeo.translate(0, 0.34, 0.06);
  const pack = new THREE.Mesh(packGeo, materials.heat);
  pack.name = "battery-pack";
  car.add(pack);

  return car;
}

/**
 * batteryTempC drives the live thermal overlay: the floor battery pack tints from
 * cool cyan (<=30 C) to hot ember (>=55 C) from the live /api/stream snapshot
 * (issue #17 B5); alarm pulses the pack. Null keeps a calm resting tint.
 */
export function ConceptEV({
  tokens,
  mode,
  selected,
  batteryTempC = null,
  alarm = false,
}: {
  tokens: ConceptEVTokens;
  mode: ChassisMode;
  selected: ChassisSystemId;
  batteryTempC?: number | null | undefined;
  alarm?: boolean | undefined;
}) {
  const group = useRef<THREE.Group>(null);
  const reveal = useRef(0);

  const built = useMemo(() => {
    const paint = new THREE.MeshPhysicalMaterial({
      color: tokens.vehiclePaint,
      metalness: 0.58,
      roughness: 0.24,
      clearcoat: 1,
      clearcoatRoughness: 0.14,
      envMapIntensity: 1.5,
      transparent: true,
    });
    const glass = new THREE.MeshPhysicalMaterial({
      color: tokens.vehicleGlass,
      metalness: 0.42,
      roughness: 0.1,
      clearcoat: 1,
      envMapIntensity: 1.8,
      transparent: true,
      opacity: 0.94,
    });
    const trim = new THREE.MeshStandardMaterial({ color: tokens.vehicleTrim, metalness: 0.78, roughness: 0.28, transparent: true });
    const tyre = new THREE.MeshStandardMaterial({ color: tokens.vehicleTrim, metalness: 0.08, roughness: 0.82, transparent: true });
    const headlights = new THREE.MeshStandardMaterial({ color: tokens.volt, emissive: tokens.volt, emissiveIntensity: 3.4, toneMapped: false, transparent: true });
    const tailLights = new THREE.MeshStandardMaterial({ color: tokens.ember, emissive: tokens.ember, emissiveIntensity: 2.2, toneMapped: false, transparent: true });
    const heat = new THREE.MeshStandardMaterial({
      color: tokens.volt,
      emissive: tokens.volt,
      emissiveIntensity: 0.12,
      transparent: true,
      opacity: 0.92,
    });
    const materials = { paint, glass, trim, tyre, headlights, tailLights, heat };
    const model = buildProceduralEV(materials);
    return { model, materials };
  }, [tokens]);

  useEffect(() => {
    return () => {
      built.model.traverse((obj) => {
        if (obj instanceof THREE.Mesh) obj.geometry.dispose();
      });
      Object.values(built.materials).forEach((material) => material.dispose());
    };
  }, [built]);

  useFrame((_, rawDelta) => {
    const delta = Math.min(rawDelta, 0.05);
    reveal.current = Math.min(1, reveal.current + delta * 0.72);
    const eased = 1 - Math.pow(1 - reveal.current, 3);
    if (group.current) {
      group.current.scale.setScalar(0.9 + eased * 0.1);
      group.current.rotation.y = -0.42 * (1 - eased);
      group.current.position.y = -0.18 * (1 - eased);
    }

    const { paint, glass, trim, tyre } = built.materials;
    const bodyTarget = mode === "systems" ? 1 : mode === "thermal" ? 0.045 : 0.13;
    const glassTarget = mode === "systems" ? 0.94 : mode === "thermal" ? 0.025 : 0.08;
    const detailTarget = mode === "systems" ? 1 : 0.18;
    paint.opacity = THREE.MathUtils.damp(paint.opacity, bodyTarget, 5.5, delta);
    paint.depthWrite = paint.opacity > 0.96;
    glass.opacity = THREE.MathUtils.damp(glass.opacity, glassTarget, 5.5, delta);
    glass.depthWrite = glass.opacity > 0.85;
    trim.opacity = THREE.MathUtils.damp(trim.opacity, detailTarget, 5.5, delta);
    tyre.opacity = THREE.MathUtils.damp(tyre.opacity, detailTarget, 5.5, delta);
    tyre.emissive.set(selected === "tyres" ? tokens.ember : tokens.vehicleTrim);
    tyre.emissiveIntensity = selected === "tyres" ? 0.22 : 0;

    // Live thermal overlay: cool cyan (<=30 C) -> hot ember (>=55 C); alarm pulses.
    const heatT = batteryTempC == null ? 0.08 : THREE.MathUtils.clamp((batteryTempC - 30) / 25, 0, 1);
    const pulse = alarm ? 0.5 + 0.5 * Math.sin(performance.now() / 90) : 0;
    built.materials.heat.emissive.copy(_cool).lerp(_hot, heatT);
    built.materials.heat.emissiveIntensity =
      (mode === "thermal" ? 0.35 : 0.12) + heatT * 2.4 + pulse * 1.6;
    const heatOpacity = mode === "thermal" ? 0.96 : mode === "xray" ? 0.4 : 0.16;
    built.materials.heat.opacity = THREE.MathUtils.damp(
      built.materials.heat.opacity,
      heatOpacity,
      5.5,
      delta,
    );
  });

  return <group ref={group}><primitive object={built.model} /></group>;
}
