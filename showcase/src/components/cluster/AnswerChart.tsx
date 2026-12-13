import { Bar, BarChart, ErrorBar, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis, CartesianGrid } from "recharts";
import type { Chart } from "@/lib/scenarios";

const axis = { stroke: "var(--muted-foreground)", fontSize: 10, fontFamily: "var(--font-mono)", tickLine: false, axisLine: false } as const;
const tip = { contentStyle: { background: "var(--panel)", border: "1px solid var(--border)", fontFamily: "var(--font-mono)", fontSize: 11 }, labelStyle: { color: "var(--muted-foreground)" } };

export function AnswerChart({ chart }: { chart: Chart }) {
  return (
    <div className="border border-border rounded-3xl bg-card p-4 shadow-soft">
      <div className="mb-3 border-b border-foreground/25 pb-3 font-mono text-[9px] tracking-[0.04em] text-muted-foreground">{chart.title}</div>
      <div className="h-56">
        <ResponsiveContainer>
          {chart.kind === "attribution" ? (
            <BarChart data={chart.bars.map((b) => ({ ...b, err: [b.km - b.lo, b.hi - b.km] }))} layout="vertical" margin={{ left: 20, right: 20 }}>
              <CartesianGrid stroke="var(--border)" horizontal={false} />
              <XAxis type="number" {...axis} unit=" km" />
              <YAxis type="category" dataKey="label" {...axis} width={100} />
              <Tooltip {...tip} cursor={{ fill: "var(--muted)" }} />
              <Bar dataKey="km" fill="var(--cyan)" barSize={14} animationDuration={900}>
                <ErrorBar dataKey="err" width={6} stroke="var(--foreground)" direction="x" />
              </Bar>
            </BarChart>
          ) : (
            <LineChart data={chart.points} margin={{ right: 10 }}>
              <CartesianGrid stroke="var(--border)" vertical={false} />
              <XAxis dataKey="t" {...axis} interval={7} />
              <YAxis {...axis} domain={["auto", "auto"]} unit={` ${chart.unit}`} width={70} />
              <Tooltip {...tip} />
              {chart.threshold !== undefined && <ReferenceLine y={chart.threshold} stroke="var(--ember)" strokeDasharray="4 4" label={{ value: "limit", fill: "var(--ember)", fontSize: 10, position: "insideTopLeft" }} />}
              <Line dataKey="v" stroke={chart.threshold !== undefined ? "var(--ember)" : "var(--cyan)"} strokeWidth={2} dot={false} animationDuration={1200} />
            </LineChart>
          )}
        </ResponsiveContainer>
      </div>
    </div>
  );
}
