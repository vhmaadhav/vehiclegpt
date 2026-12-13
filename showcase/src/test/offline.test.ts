import { readFileSync, readdirSync, statSync, existsSync } from "node:fs";
import { join, extname } from "node:path";
import { describe, expect, it } from "vitest";

/**
 * Static offline guarantee (issue #17 A4): the showcase must make ZERO external
 * requests. Inter Tight + JetBrains Mono are self-hosted (public/fonts.css +
 * public/fonts/*.woff2); no fonts.googleapis.com / fonts.gstatic.com link may
 * return, and no src file may reference an external origin at module scope.
 */

const ROOT = join(__dirname, "..", "..");
const SRC = join(ROOT, "src");
const PUBLIC_FONTS = join(ROOT, "public", "fonts");
const FONTS_CSS = join(ROOT, "public", "fonts.css");

function* walk(dir: string): Generator<string> {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) yield* walk(p);
    else yield p;
  }
}

const SOURCE_EXTENSIONS = new Set([".ts", ".tsx", ".css", ".js", ".html", ".json"]);

/** External origins that must never appear in showcase source or public assets. */
const FORBIDDEN_HOSTS = ["fonts.googleapis.com", "fonts.gstatic.com"];

/** This test carries the forbidden needles in its own source, so it skips itself. */
const SELF_PATH = join("src", "test", "offline.test.ts");

function isSelf(p: string): boolean {
  return p.replace(/\\/g, "/").endsWith(SELF_PATH);
}

describe("self-hosted fonts", () => {
  it("ships public/fonts.css with Inter Tight + JetBrains Mono @font-face rules", () => {
    expect(existsSync(FONTS_CSS)).toBe(true);
    const css = readFileSync(FONTS_CSS, "utf-8");
    expect(css).toContain("'Inter Tight'");
    expect(css).toContain("'JetBrains Mono'");
    expect(css.match(/@font-face/g)?.length).toBeGreaterThanOrEqual(4);
  });

  it("points every @font-face src at a committed /fonts/*.woff2 file", () => {
    const css = readFileSync(FONTS_CSS, "utf-8");
    const files = [...css.matchAll(/url\('\/fonts\/([^']+)'\)/g)].map((m) => m[1]!);
    expect(files.length).toBeGreaterThanOrEqual(4);
    for (const f of files) {
      const p = join(PUBLIC_FONTS, f);
      expect(existsSync(p), f).toBe(true);
      expect(statSync(p).size, f).toBeGreaterThan(10_000);
    }
  });
});

describe("zero external requests", () => {
  it("has no fonts.googleapis.com / fonts.gstatic.com link in any source file", () => {
    for (const p of walk(SRC)) {
      if (!SOURCE_EXTENSIONS.has(extname(p)) || isSelf(p)) continue;
      const text = readFileSync(p, "utf-8");
      for (const host of FORBIDDEN_HOSTS) {
        expect(text.includes(host), `${p} references ${host}`).toBe(false);
      }
    }
  });

  it("keeps fonts.css itself free of external URLs", () => {
    const css = readFileSync(FONTS_CSS, "utf-8");
    expect(css).not.toMatch(/https?:\/\//);
  });
});
