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
- Light theme is a first-class warm-paper theme, not an inversion.

## What was learned from others
- uv: the install command sits near the top, and the claim links to the methodology.
- Quirk: a live circuit with a menu of examples is the right idea; it is dated and explains little, so the
  playground adds a plain-words explanation and a classical analogy per preset.
- PennyLane: two clear calls to action. Avoid its cookie banner and promo strips. NVIDIA cuQuantum's cookie
  wall is the anti-example; this site sets no cookies and shows no banner.
- Pyodide console: loading is honest and on demand.

## Color (OKLCH, to be contrast-checked in both themes at build)
Dark: ground `oklch(16% 0.02 255)`, raised `oklch(20% 0.02 255)`, text `oklch(93% 0.01 255)`,
muted text `oklch(72% 0.02 255)`, accent amber `oklch(80% 0.15 75)`, series grey-blue `oklch(62% 0.03 255)`.
Light: ground `oklch(98% 0.008 85)`, text `oklch(22% 0.02 255)`, accent `oklch(52% 0.13 60)` (darker so it passes on paper).
Accent marks the qsim-gpu series, links, focus ring and the primary button. Nothing else is coloured, except
a second chart hue for a third series, picked to stay distinguishable without colour (direct labels, dash patterns).

## Typography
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
