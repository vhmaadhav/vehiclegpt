export const PLANNER_DEFAULTS = {
  socPct: 71,
  consumptionKwh100km: 16.8,
  packKwh: 75,
  chargerKw: 50,
} as const;

export type TripPlan = {
  distanceKm: number;
  reservePct: number;
  usableKwh: number;
  neededKwh: number;
  usableRangeKm: number;
  marginKm: number;
  feasible: boolean;
  chargeNeededKwh: number;
  chargeMinutes: number;
};

/** Deterministic F1 trip-feasibility arithmetic from the VehicleGPT prototype. */
export function computeTripPlan(distanceKm: number, reservePct: number): TripPlan {
  const soc = Math.max(0, Math.min(100, PLANNER_DEFAULTS.socPct));
  const consumption = Math.max(1, PLANNER_DEFAULTS.consumptionKwh100km);
  const distance = Math.max(0, distanceKm);
  const capacity = Math.max(1, PLANNER_DEFAULTS.packKwh);
  const reserve = Math.max(0, Math.min(50, reservePct));
  const currentKwh = capacity * soc / 100;
  const reserveKwh = capacity * reserve / 100;
  const usableKwh = Math.max(0, currentKwh - reserveKwh);
  const neededKwh = distance / 100 * consumption;
  const usableRangeKm = usableKwh / consumption * 100;
  const marginKm = usableRangeKm - distance;
  const feasible = marginKm >= 0;
  const chargeNeededKwh = feasible ? 0 : Math.max(0, neededKwh - usableKwh);
  const chargeMinutes = chargeNeededKwh > 0 ? chargeNeededKwh / PLANNER_DEFAULTS.chargerKw * 60 : 0;

  return {
    distanceKm: distance,
    reservePct: reserve,
    usableKwh: Math.round(usableKwh * 100) / 100,
    neededKwh: Math.round(neededKwh * 100) / 100,
    usableRangeKm: Math.round(usableRangeKm * 10) / 10,
    marginKm: Math.round(marginKm * 10) / 10,
    feasible,
    chargeNeededKwh: Math.round(chargeNeededKwh * 100) / 100,
    chargeMinutes: Math.round(chargeMinutes * 10) / 10,
  };
}
