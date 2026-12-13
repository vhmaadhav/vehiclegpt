export type CabinMode = "driving" | "parked";

/** NHTSA-inspired driving lock from the prototype: charts and drawers stay parked. */
export function evidenceUnlocked(mode: CabinMode): boolean {
  return mode === "parked";
}
