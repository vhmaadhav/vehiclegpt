import { useEffect, useState } from "react";

export type Theme = "day" | "night";
const KEY = "vgpt-theme";
const EVENT = "vgpt-theme";

export function applyTheme(t: Theme) {
  document.documentElement.classList.toggle("dark", t === "night");
  localStorage.setItem(KEY, t);
  window.dispatchEvent(new CustomEvent(EVENT));
}

/** Current cabin theme; read in an effect so SSR markup never mismatches. */
export function useTheme(): [Theme, (t: Theme) => void] {
  const [theme, setTheme] = useState<Theme>("day");
  useEffect(() => {
    const read = () => setTheme(document.documentElement.classList.contains("dark") ? "night" : "day");
    const saved = localStorage.getItem(KEY);
    if (saved === "night" || saved === "day") document.documentElement.classList.toggle("dark", saved === "night");
    read();
    window.addEventListener(EVENT, read);
    return () => window.removeEventListener(EVENT, read);
  }, []);
  return [theme, applyTheme];
}
