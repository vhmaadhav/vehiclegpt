export const CHASSIS_MODES = [
  { id: "systems", label: "Systems" },
  { id: "thermal", label: "Thermal" },
  { id: "xray", label: "X-ray" },
] as const;

export type ChassisMode = (typeof CHASSIS_MODES)[number]["id"];
export type ChassisSystemId = "battery" | "front-drive" | "rear-drive" | "tyres" | "suspension";

export type ChassisSystem = {
  id: ChassisSystemId;
  short: string;
  name: string;
  code: string;
  metric: string;
  unit: string;
  detail: string;
  signal: string;
  trust: string;
  status: string;
  warning?: boolean;
};

export const CHASSIS_SYSTEMS: ChassisSystem[] = [
  {
    id: "battery",
    short: "HV pack",
    name: "Structural battery",
    code: "BMS · 96S · 12 MODULES",
    metric: "71",
    unit: "% SOC",
    detail: "Module temperature spread 1.8 °C · coolant loop active",
    signal: "batt_temp_c",
    trust: "0.98",
    status: "Nominal",
  },
  {
    id: "front-drive",
    short: "Front drive",
    name: "Front drive unit",
    code: "INV-F · PMSM · FOC",
    metric: "8.6",
    unit: "kW",
    detail: "Torque vector online · pack draw 14.2 kW",
    signal: "pack_kw",
    trust: "0.99",
    status: "Delivering",
  },
  {
    id: "rear-drive",
    short: "Rear drive",
    name: "Rear drive unit",
    code: "INV-R · PMSM · FOC",
    metric: "5.6",
    unit: "kW",
    detail: "Rear axle contributing 39% of current tractive power",
    signal: "pack_kw",
    trust: "0.99",
    status: "Delivering",
  },
  {
    id: "tyres",
    short: "Tyre RL",
    name: "Rear-left tyre",
    code: "TPMS · CORNER RL",
    metric: "214",
    unit: "kPa",
    detail: "Pressure is 21 kPa below the 235 kPa nominal setpoint",
    signal: "tyre_kpa_rl",
    trust: "0.62",
    status: "Low pressure",
    warning: true,
  },
  {
    id: "suspension",
    short: "Suspension",
    name: "Adaptive suspension",
    code: "4-CORNER · RIDE CONTROL",
    metric: "62",
    unit: "km/h",
    detail: "All four corners streaming · ride height nominal",
    signal: "speed_kmh",
    trust: "0.99",
    status: "Nominal",
  },
];

export const BATTERY_MODULE_TEMPS = [30.8, 31.1, 31.4, 30.9, 31.7, 32.2, 31.5, 30.7, 31.2, 32.6, 31.9, 30.8] as const;

export function getChassisSystem(id: ChassisSystemId): ChassisSystem {
  return CHASSIS_SYSTEMS.find((system) => system.id === id) ?? CHASSIS_SYSTEMS[0]!;
}
