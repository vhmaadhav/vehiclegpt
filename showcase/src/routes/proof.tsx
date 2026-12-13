import { createFileRoute } from "@tanstack/react-router";
import { CERT616, LIMITS, PROOF } from "@/lib/scenarios";

export const Route = createFileRoute("/proof")({
  head: () => ({
    meta: [
      { title: "VehicleGPT · Proof" },
      {
        name: "description",
        content:
          "Measured results with provenance: Pi 5 latency, memory, real CAN and SOME/IP captures, and stated limits.",
      },
      { property: "og:title", content: "VehicleGPT · Proof" },
      {
        property: "og:description",
        content: "Every claim measured on a Raspberry Pi 5 with the network removed.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Proof,
});

const safety = [
  { name: "No TCP/UDP route from the AI namespace", note: "DNS still reaches the host resolver" },
  { name: "AI namespace cannot see vcan0", note: "virtual CAN, not physical No-ACK" },
  { name: "LUKS2 image holds no plaintext marker", note: "opt-in; default SQLite is plaintext" },
  { name: "Critical questions bypass the model", note: "fixed safety escalation" },
  { name: "Committed batches survive SIGKILL", note: "not an SD-card power cut" },
];

function Proof() {
  return (
    <main className="mx-auto max-w-[1500px] px-3 pb-24 pt-8 sm:px-6 sm:pt-12">
      <div className="font-mono text-[10px] tracking-[0.2em] text-ember">
        Measured on Raspberry Pi 5 · every figure tagged with its source
      </div>
      <h1 className="mt-3 max-w-5xl text-5xl font-light leading-[1.02] tracking-[-0.045em] md:text-7xl">
        The model never writes a number.
      </h1>
      <p className="mt-2 max-w-2xl text-muted-foreground">
        Code computes every figure, Q-SIG checks each signal can be trusted for the question, and
        the claim-evidence ledger traces every number back to a tool result.
      </p>

      <section className="mt-10 grid grid-cols-2 gap-px border border-border rounded-3xl bg-border roadbook-shadow md:grid-cols-4">
        {PROOF.map((p, i) => (
          <div key={p.label} className="bg-card p-5" style={{ animationDelay: `${i * 60}ms` }}>
            <div className="font-display text-4xl font-semibold tabular-nums text-glow md:text-5xl">
              {p.value}
              <span className="ml-1 text-lg text-muted-foreground">{p.unit}</span>
            </div>
            <div className="mt-1 text-xs text-muted-foreground">{p.label}</div>
            <div className="mt-3 flex flex-wrap items-center gap-1.5">
              <span className="rounded-full bg-muted px-2 py-0.5 font-mono text-[10px]">
                {p.tier}
              </span>
            </div>
            <div
              className="mt-1.5 truncate font-mono text-[10px] text-muted-foreground/80"
              title={p.source}
            >
              {p.source}
            </div>
          </div>
        ))}
      </section>

      <div className="mt-8 grid gap-6 lg:grid-cols-2">
        <section className="border border-border rounded-3xl bg-card p-5 roadbook-shadow">
          <div className="mb-1 font-mono text-[10px] tracking-[0.04em] text-muted-foreground">
            cert_616 · 616 questions · Qwen3-0.6B-v4.1-Q4_0 · Pi 5
          </div>
          <div className="mb-5 font-display text-2xl">
            Exact <span className="text-cyan">77.76%</span>{" "}
            <span className="text-muted-foreground">
              · 479/616 on the shipped L3 stack · measured, not estimated
            </span>
          </div>
          <ul className="space-y-3">
            {CERT616.map((s) => {
              const shipped = s.layer.startsWith("L3");
              return (
                <li
                  key={s.layer}
                  className="grid grid-cols-[11rem_minmax(0,1fr)_4.5rem] items-center gap-3 font-mono text-xs"
                >
                  <span
                    className={`truncate ${shipped ? "text-foreground" : "text-muted-foreground"}`}
                  >
                    {s.layer}
                  </span>
                  <span className="relative h-2 bg-muted">
                    <span
                      className={`absolute inset-y-0 left-0 ${shipped ? "bg-cyan glow-cyan" : "bg-foreground/40"}`}
                      style={{ width: `${(s.exactPct / 80) * 100}%` }}
                    />
                    <span
                      className="absolute inset-y-[-3px] left-[97.2%] w-px bg-foreground/60"
                      title="77.76% shipped"
                    />
                  </span>
                  <span
                    className={`text-right tabular-nums ${shipped ? "text-cyan" : "text-muted-foreground"}`}
                  >
                    {s.exactPct.toFixed(2)}% · SW {s.silentWrong}
                  </span>
                </li>
              );
            })}
          </ul>
          <p className="mt-4 font-mono text-[10px] text-muted-foreground">
            SW = silent-wrong answers out of 616. The typed-tool and router layers cut them from 74
            to 29; the router sent 0/200 blind-cert questions to a wrong path (82 fast-path
            bypasses, all correct). Source: results/v4_prod/pi5_q4_v4_1_cert616_rerun.json.
          </p>
        </section>

        <section className="border border-border rounded-3xl bg-card p-5 roadbook-shadow">
          <div className="mb-4 font-mono text-[10px] tracking-[0.04em] text-muted-foreground">
            Safety proofs
          </div>
          <ul className="divide-y">
            {safety.map((s) => (
              <li
                key={s.name}
                className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-3 py-3"
              >
                <span className="min-w-0">
                  <span className="block">{s.name}</span>
                  <span className="block text-xs text-muted-foreground">{s.note}</span>
                </span>
                <span className="shrink-0 rounded-full bg-muted px-2 py-0.5 font-mono text-[10px]">
                  Recorded on Pi 5
                </span>
              </li>
            ))}
          </ul>
          <div className="mt-4 border-t pt-4 font-mono text-[10px] leading-relaxed text-muted-foreground">
            Voice: offline ASR/TTS endpoints are wired end-to-end (/api/asr, /api/tts); the measured
            human-voice run on the shipped v4.1 stack is pending (issue #3).
            <br />
            Memory: llama-server cgroup peak 582.64 MiB of a 2048 MiB cap, swap disabled,
            throttled=0x0 during the live smoke.
          </div>
        </section>
      </div>

      <section className="mt-6 rounded-3xl border border-border bg-card p-5">
        <div className="mb-3 font-mono text-[10px] tracking-[0.04em] text-muted-foreground">
          Known limits · stated, not hidden
        </div>
        <ul className="grid gap-2 text-sm md:grid-cols-2">
          {LIMITS.map((l) => (
            <li key={l} className="flex gap-2">
              <span className="mt-2 size-1.5 shrink-0 rounded-full bg-ember" />
              {l}
            </li>
          ))}
        </ul>
      </section>
    </main>
  );
}
