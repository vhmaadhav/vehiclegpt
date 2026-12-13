import { Link } from "@tanstack/react-router";
import { useEffect, useState } from "react";
import { Moon, Sun } from "lucide-react";
import { useTheme } from "@/lib/theme";

const nav = [
  { to: "/", label: "Vehicle" },
  { to: "/planner", label: "Planner" },
  { to: "/replay", label: "Replay" },
  { to: "/incident", label: "Incident" },
  { to: "/proof", label: "Proof" },
] as const;

function Clock() {
  const [now, setNow] = useState("");
  useEffect(() => {
    const tick = () => setNow(new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false }));
    tick();
    const id = setInterval(tick, 15000);
    return () => clearInterval(id);
  }, []);
  return <span className="tnum w-11 text-right">{now}</span>;
}

export function StatusStrip() {
  const [theme, setTheme] = useTheme();
  return (
    <header className="sticky top-0 z-40 bg-background/80 backdrop-blur-xl">
      <div className="mx-auto grid max-w-[1440px] grid-cols-[minmax(0,1fr)_auto] items-center gap-4 px-4 py-4 sm:px-8 md:grid-cols-[1fr_auto_1fr]">
        <Link to="/" className="flex min-w-0 items-center gap-2.5" aria-label="VehicleGPT home">
          <span className="relative grid size-8 shrink-0 place-items-center rounded-full bg-foreground">
            <span className="size-2.5 rounded-full bg-volt" />
          </span>
          <span className="truncate text-[17px] font-semibold tracking-[-0.02em]">VehicleGPT</span>
        </Link>

        <nav className="order-last col-span-2 flex min-w-0 justify-center gap-1 rounded-full bg-muted p-1 md:order-none md:col-span-1" aria-label="Main navigation">
          {nav.map((item) => (
            <Link key={item.to} to={item.to} activeOptions={{ exact: true }}
              className="min-w-0 flex-1 rounded-full px-2 py-1.5 sm:px-5 text-center text-sm text-muted-foreground transition-colors hover:text-foreground data-[status=active]:bg-card data-[status=active]:text-foreground data-[status=active]:shadow-soft md:flex-none">
              {item.label}
            </Link>
          ))}
        </nav>

        <div className="flex items-center justify-end gap-4 text-sm text-muted-foreground">
          <span className="hidden items-center gap-2 lg:flex"><span className="size-1.5 rounded-full bg-volt-ink" />Offline · on-device</span>
          <Clock />
          <button onClick={() => setTheme(theme === "day" ? "night" : "day")} aria-label={theme === "day" ? "Switch to night mode" : "Switch to day mode"}
            className="relative flex h-8 w-14 shrink-0 items-center justify-between rounded-full bg-muted px-2 text-muted-foreground outline-hidden ring-ring transition-colors focus-visible:ring-2">
            <Sun className="size-3.5" aria-hidden="true" />
            <Moon className="size-3.5" aria-hidden="true" />
            <span className={`absolute top-1 grid size-6 place-items-center rounded-full bg-card text-foreground shadow-soft transition-all duration-300 ${theme === "night" ? "left-7" : "left-1"}`}>
              {theme === "night" ? <Moon className="size-3.5" aria-hidden="true" /> : <Sun className="size-3.5" aria-hidden="true" />}
            </span>
          </button>
        </div>
      </div>
    </header>
  );
}
