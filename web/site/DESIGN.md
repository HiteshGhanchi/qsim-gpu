# Design

Dark-first documentation layout, calm and dense, with one strong accent. Ruff's structure and confidence,
a different surface.

## What was taken from Ruff (docs.astral.sh/ruff)
- Tagline first, then a benchmark bar chart on the first screen, then a short plain caveat under it.
- A row of small badges, then a short feature list.
- A calm, dense, dark-first documentation shell: top bar with search, repo link, and a visible
  "Docs | Playground" pair.
- Confidence: the claim and its methodology are linked, not hidden.

## What was changed
- Palette: deep blue-black ground with amber as the single accent (Ruff is purple). Muted slate for
  comparison bars, amber only for qsim-gpu.
- No logo copy, no emoji bullets: bullets are plain rules or a small square marker drawn in CSS.
- The hero chart is time per gate against qubit count (and a simulator comparison view), built from stored
  JSON, with GPU, driver and source file named under it. Ruff's chart is an image; ours is SVG with a table.
- Type: system stacks only (no font downloads, no third-party fonts). Monospace for numbers and commands.
- Light theme is a first-class cool-grey paper theme with the same amber family (darker, so it passes), not an inversion.

## What was learned from others
- uv: the install command sits near the top, and the claim links to the methodology.
- Quirk: a live circuit with a menu of examples is the right idea; it is dated and explains little, so the
  playground adds a plain-words explanation and a classical analogy per preset.
- PennyLane: two clear calls to action. Avoid its cookie banner and promo strips. NVIDIA cuQuantum's cookie
  wall is the anti-example; this site sets no cookies and shows no banner.
- Pyodide console: loading is honest and on demand.

## Color (OKLCH tokens in `assets/site.css`; contrast checked in both themes on 2026-12-09)
Dark: ground `oklch(16% 0.02 255)`, raised `oklch(20% 0.02 255)`, text `oklch(93% 0.01 255)`, muted text `oklch(76% 0.02 255)`,
accent amber `oklch(80% 0.15 75)`, series slate `oklch(70% 0.04 255)`.
Light: ground `oklch(98.8% 0.004 250)`, text `oklch(22% 0.02 255)`, muted `oklch(42% 0.02 255)`, accent `oklch(48% 0.13 55)`.
Measured ratios: text 15.7 (dark) and 16.6 (light); muted 8.1 or more; accent on ground 10.1 and 6.6; button text on accent 9.9 and 6.5;
control borders and chart series 3.5 or more. The accent marks the qsim-gpu series, links, focus ring and primary button.
Series are also told apart by direct labels and line patterns, never by colour alone.

## Typography
System stacks are a deliberate choice: the brief forbids third-party fonts and no font file was approved for download.
A self-hosted face can replace them later by changing two custom properties.
`system-ui` sans for text, `ui-monospace` for numbers, code and axis labels. Body 17px/1.6, measure ~68ch on
Read pages. Tabular numerals in tables and charts. Headings tight, modest scale (about 1.25).

## Layout and shape
Top bar (name, search, Docs | Playground | Results | Learn, GitHub). Content column centred, wide hero chart.
Read pages get a left section list on desktop and a collapsible list on mobile. Corners 6px, hairline borders,
no shadows and no cards-in-cards. Mobile first breakpoints by content, not device.

## Modes by surface
- Landing: Persuade. One screen: tagline, chart, badges, install, two buttons; then headline figures and the
  honest-limits strip.
- Playground: Operate. Dense tool layout, native controls, visible state, clear loading, failure and no-JS states.
- Results and Learn: Read. Narrow measure, one chart per question, each with GPU, driver, source file and a
  line saying it was measured on that GPU and not in the visitor's browser.

## Charts
Inline SVG drawn from JSON by a small ES module. Direct labels on series, axis ticks in monospace, a
"Table" toggle under every chart that shows the same data. Honours reduced motion (no animation by default).

## Motion
Almost none. Hover and focus changes only; chart bars do not animate. `prefers-reduced-motion` respected.
