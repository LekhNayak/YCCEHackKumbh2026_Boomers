# THEME.md — Monochrome "Soft Paper" Design System

A framework-agnostic visual specification. Give this file to a coding agent in an empty repository and it should be able to reproduce the look, feel and polish of the reference interface without seeing it.

**Evidence labels used throughout**

| Label | Meaning |
|---|---|
| **[M]** | Measured: read directly from the reference's styles, built CSS or assets. |
| **[I]** | Inferred: a reasonable value chosen to fill a gap. Not confirmed. |
| **[R]** | Recommended: a deliberate correction or addition for the new build. The reference does not do this. |

Tailwind CSS v4 default scales are referenced by name (`gray-200`, `rounded-xl`, `text-sm`, `p-4`). Their raw values are given the first time they matter so no framework is required.

---

## 1. Design Philosophy and Visual Identity

**One-sentence identity:** a calm, near-monochrome workspace on warm-white "paper", where structure comes from hairline borders and soft off-white panels, and the only strong colour is a single near-black accent `#252525`.

Principles (each is observable in the reference):

1. **Neutral first, colour only as signal.** The whole UI is grayscale. Hue appears only for status (green/amber/red), score meters, and tiny category chips. Brand colour is *black*, not a hue. **[M]**
2. **Borders over shadows.** Containers are defined by a 1px gray border and a slightly tinted fill. Shadows are rare and faint (`shadow-sm`, `shadow-md` on popovers, one custom modal shadow). **[M]**
3. **Generously rounded, never pill-everything.** Panels and cards use 16px (`rounded-2xl`), controls 12px (`rounded-xl`), small controls 8px (`rounded-lg`). Pills (`rounded-full`) are reserved for chips, avatars, hero CTAs and the chat input. **[M]**
4. **Small, quiet type.** Body UI text is 14px, secondary 12px, micro-labels 11px. Large type appears only on the marketing hero and section headings. **[M]**
5. **Black is the action colour.** Primary buttons are solid `#252525` (or `black`) with white text; hover darkens, never changes hue. **[M]**
6. **Soft panels inside a white canvas.** The app shell is white; the navigation panels float on it as inset, bordered, off-white (`#F9F9F9`) rounded rectangles with an 8px gutter around them. **[M]**
7. **Motion is slow and calm** on marketing surfaces (300–700 ms, scroll-linked), and nearly instant on app controls (150 ms default). **[M]**

What it is **not**: no gradients on UI chrome, no coloured brand accents, no glassmorphism except on the landing-page nav and benefit cards, no dark mode, no heavy drop shadows, no emoji, no illustrated mascots.

---

## 2. Overall Look and Feel

- **Marketing/landing:** an almost-white marble/crumpled-paper texture (very low contrast, ≈ `#F4F4F4`–`#FFFFFF`) fixed behind the page, large bold centred headline, a laptop product screenshot that scales and splits into three as the user scrolls, a five-step dashed timeline that pins and advances on scroll, a row of five frosted cards with huge outlined-looking numerals, then a near-black footer (`#151515`). **[M]**
- **Auth:** a centred card on a concentric-ring grayscale radial background with six slowly orbiting dots. **[M]**
- **Application:** a two-pane shell. Left: a collapsible rounded sidebar panel. Right: a breadcrumb bar (also a rounded panel) above a scrolling content area. Content pages are either a **two-column "filter rail + results"** layout or a **card grid**. **[M]**
- **Immersive mode (video interview):** the one place pure black appears as a large surface: a black video stage on the left, a white chat column on the right. **[M]**
- **Overall density:** compact. Controls are 32–40 px tall; page padding is 12–24 px.

---

## 3. Color System

### 3.1 Core neutrals **[M]**

```css
:root {
  /* Brand / action */
  --ink:            #252525;  /* primary buttons, logo disc, active timeline dot, active tab, big numerals */
  --ink-hover:      #000000;  /* hover/pressed state of --ink buttons */
  --ink-deep:       #151515;  /* footer background */

  /* Surfaces */
  --surface-page:   #FFFFFF;  /* app canvas, cards, modals */
  --surface-panel:  #F9F9F9;  /* sidebar, breadcrumb bar, list rails */
  --surface-chip:   #F2F2F2;  /* landing nav pills */
  --surface-chat:   #F2F2F5;  /* chat column wrapper (faint cool tint) */
  --surface-chat-note: #E2E2E5; /* status strip inside chat */
  --surface-muted:  #FAFAFA;  /* mini stat tiles */
  --surface-sunken: rgb(249 250 251 / .4);   /* results pane behind white cards (gray-50 @ 40%) */
  --surface-hover:  #EAEAEA;  /* sidebar item hover AND active */

  /* Lines */
  --line-panel:     #E5E5E5;  /* border around floating panels */
  --line:           #E5E7EB;  /* gray-200: default 1px border on cards, inputs, dividers */
  --line-strong:    #D1D5DC;  /* gray-300: divider inside panels, input hover/outlines, modal border (#D5D5D5 variant) */
  --line-faint:     #F3F4F6;  /* gray-100: row separators, modal header/footer rules */
  --line-focus:     #99A1AF;  /* gray-400: focused input border */

  /* Text (Tailwind v4 grays, hex = standard conversion of the measured oklch values) */
  --text-strong:    #101828;  /* gray-900 — page titles, selected row title */
  --text:           #1E2939;  /* gray-800 — headings in cards, values */
  --text-body:      #364153;  /* gray-700 — control labels, nav items */
  --text-muted:     #4A5565;  /* gray-600 — secondary body */
  --text-subtle:    #6A7282;  /* gray-500 — descriptions, helper, icons in nav */
  --text-faint:     #99A1AF;  /* gray-400 — micro-labels, placeholders, empty-state icons */
  --text-ghost:     #D1D5DC;  /* gray-300 — big empty-state icons, struck-through steps */
  --text-on-ink:    #FFFFFF;
}
```

Usage notes **[M]**
- Default page text is `#000`/`gray-900`. Descriptions are `gray-500`. Micro-labels (uppercase 11px) are `gray-400`.
- Landing-page subheading text is `gray-700`; card captions `gray-500`.
- Footer text is `gray-300` (body), `gray-400` (labels/blurbs), `white` (links on hover, project names), on `#151515` with a `gray-700` top rule.

### 3.2 Semantic / status colours **[M]** (Tailwind v4 palette)

Each status uses a *triplet*: icon/stroke (500), text (600 or 700), soft background (50), optional border (200).

| Meaning | Soft bg | Text | Icon/stroke/bar | Border |
|---|---|---|---|---|
| Success / strong | `#ECFDF5` emerald-50 | `#007A55` emerald-700 (big numerals `#009966` 600) | `#00BC7D` emerald-500 | `#A4F4CF` emerald-200 |
| Good | `#F0FDF4` green-50 | `#008236` green-700 (numerals `#00A63E`) | `#00C950` green-500 | `#B9F8CF` green-200 |
| Warning / partial | `#FFFBEB` amber-50 | `#BB4D00` amber-700 (numerals `#E17100`) | `#FE9A00` amber-500 | `#FEE685` amber-200 |
| Danger / missing | `#FEF2F2` red-50 | `#C10007` red-700 / `#E7000B` red-600 | `#FB2C36` red-500, `#FF6467` red-400 for soft icons | `#FFC9C9` red-200 |
| Info (rare) | `#EFF6FF` blue-50 | `#1447E6` blue-700 | `#3080FF` blue-500 | `#90C5FF` blue-300 |
| Neutral/other category | `#F3E8FF` purple-100 | `#8200DB` purple-700 | — | — |
| Destructive solid | — | white on `#E7000B`/`#C10007` hover | — | — |

Score→colour mapping used for meters: `≥75 emerald-500`, `55–74 green-500`, `40–54 amber-500`, `<40 red-500`. **[M]**
Rating 1–10 mapping for result tiles: `≥8` green, `5–7` yellow/amber, `<5` red, each as `border-2 + 50 background + 600 numeral`. **[M]**

Tag chips for categories use `bg-{hue}-100 text-{hue}-700` (green/blue/purple). **[M]**

Demo/notice banner: `amber-50` fill, `amber-200` border, `amber-700` title, `amber-600` body, `amber-100` hover. **[M]**

### 3.3 Overlays **[M]**
- Modal scrim: `rgb(0 0 0 / .40–.50)` with `backdrop-blur 2px` (interview feedback) or `#A5A5A5 @50%` + `backdrop-blur-sm` (profile modal, a lighter gray scrim).
- Drawer scrim: `rgb(0 0 0 / .30)` + `backdrop-blur 1px`.
- Translucent white: `white/70`, `/80`, `/90` for hover rows, floating cards, and modal panels.

### 3.4 Colours that exist in the reference but you should NOT copy **[R]**
The reference's stylesheet declares an indigo/violet/cyan token set (`--primary: 245 58% 51%`, `--accent: 180 78% 55%`, `--primary-glow`, hero/card gradients). **It is dead code**: its Tailwind classes (`text-primary`, `bg-primary`, `text-muted-foreground`, `bg-accent`) generate no CSS in the build, so none of those hues render. Do not reintroduce indigo as a brand colour. The only stray hues in the UI are an indigo "Get Feedback" button, indigo focus ring on the chat input and an indigo hover tint on a list row; treat these as inconsistencies and use the neutral `--ink`/gray equivalents instead.

### 3.5 Contrast **[M/I]**
- `#252525` on white ≈ 15.6:1; white on `#252525` ≈ 15.6:1. AAA.
- `gray-500 #6A7282` on white ≈ 4.8:1: OK for 12 px+ text.
- `gray-400 #99A1AF` on white ≈ 2.6:1: **decorative/micro-label only**, never for essential information at body size. **[I]**

---

## 4. Typography System

**Font family [M]:** no web font is loaded. The UI renders in the platform UI sans stack:

```css
--font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", "Noto Sans", Arial, sans-serif,
             "Apple Color Emoji", "Segoe UI Emoji", "Segoe UI Symbol", "Noto Color Emoji";
```

Keep this system stack to match. **[R]** If a webfont is wanted for consistency across OSes, use **Inter** (400/500/600/700/800) with the same sizes below; it is visually compatible with the Segoe/SF rendering seen in the reference.

**Document-preview font [M]:** a rendered resume "paper" uses `"Latin Modern Roman", "CMU Serif", "Times New Roman", Times, serif`, colour `#111`. Use a serif only for such document-preview surfaces, never for chrome.

**Monospace:** none used. **[M]**

### 4.1 Scale **[M]** (rem at 16 px root; line-height in parens)

| Token | Size | Line-height | Typical use |
|---|---|---|---|
| `text-micro` | 10px (`text-[10px]`) | 1.4 | tiny badges ("MUST HAVE"), chart captions |
| `text-label` | 11px (`text-[11px]`) | 1.4 | uppercase field labels, helper text, tag chips |
| `text-xs` | 12px | 16px (1.333) | descriptions, nav subtitle, meta rows, chat meta |
| `text-sm` | 14px | 20px (1.43) | **default UI text**, buttons, inputs, nav items |
| `text-base` | 16px | 24px | footer brand, landing nav text, mobile body |
| `text-lg` | 18px | 28px | page title in side rails, modal titles, card H2 |
| `text-xl` | 20px | 28px | page `<h1>` in app content, footer brand |
| `text-2xl` | 24px | 32px | auth card title, big stat value |
| `text-3xl` | 30px | 1.2 | section heading (mobile) |
| `text-4xl` | 36px | 40px | score numerals |
| `text-5xl` | 48px | 1 | section heading (desktop), mobile hero H1 |
| `text-6xl`/`7xl` | 60/72px | 1 | desktop hero H1 |
| `text-[8rem]` | 128px | — | decorative card numerals |

### 4.2 Weights **[M]**
`400` body · `500` (`font-medium`) buttons, nav labels, names · `600` (`font-semibold`) card/page titles, row titles, uppercase labels · `700` (`font-bold`) hero H1, big numbers · `800` (`font-extrabold`) landing section H2.

### 4.3 Hierarchy recipes **[M]**

| Role | Recipe |
|---|---|
| Hero H1 | 60–72px (48 on phones) / bold / `leading:1` / centred / `text-black` |
| Hero H2 | 30–36px (24 on phones) / regular / centred (the reference intended an accent colour; in a monochrome build use `--text-muted`) |
| Landing section H2 | 30px mobile → 48px desktop / **800** / `gray-900` / centred; sub-copy 18–20px `gray-700`, max 42rem |
| App page title (`h1`) | 20px / 600 / `gray-900`; subtitle 14px `gray-500` |
| Side-rail title | 18px / 600 / `gray-800`; subtitle 12px `gray-400` |
| Card title | 14px / 600 / `gray-800`; with 16px icon `gray-500` at 8px gap |
| Uppercase micro-label | 11px / 600 / `gray-400` / `uppercase` / `tracking-wider` (0.05em) — or 0.025em when inline in lists |
| Field label (profile) | 12.8px (`0.8rem`) / 400 / `gray-400` |
| Body | 14px / 400 / `gray-700`, line-height `snug` (1.375) in dense lists, `relaxed` (1.625) for paragraph feedback |
| Numerals in stats | `tabular-nums`, 24px/700/`gray-800` |
| Breadcrumb | 14px / `gray-600`; parents at `opacity-70`; separator `/` at `opacity-50`; current page 500 `gray-800` |
| Letter-spacing | default `0` almost everywhere; `tracking-wide` (0.025em) on the landing logo word; `tracking-wider` on uppercase labels |
| Truncation | `truncate` on single-line meta; `line-clamp-2` on titles/evidence |

---

## 5. Spacing and Sizing System

**Base unit:** 4 px (`--spacing: 0.25rem`) **[M]**. Common steps actually used:

| Step | px | Used for |
|---|---|---|
| 0.5 | 2 | micro gaps, chip padding-y |
| 1 | 4 | segmented-control padding, tight gaps |
| 1.5 | 6 | icon-text gaps in small buttons, chip row gap |
| 2 | 8 | **shell gutter**, inline gap, panel inner gap |
| 2.5 | 10 | control padding-y (inputs 10px), list-row padding |
| 3 | 12 | list item padding, header gap, drawer gutter |
| 4 | 16 | **standard card padding**, grid gap |
| 5 | 20 | roomy card padding (report cards) |
| 6 | 24 | side-rail / page padding (desktop), card padding in the shared Card primitive |
| 8 | 32 | benefit-card padding, hero spacing |
| 10–12 | 40–48 | section gaps on mobile |
| 20–24 | 80–96 | landing section vertical padding / hero offsets |

**Control heights [M]:** icon button 32/36/40 (`icon-sm/icon/icon-lg`); button 32 (sm) / 36 (default) / 40 (lg); text input 36 (primitive) or ≈ 40 with `py-2.5` (app forms); tab list 36; segmented control ≈ 36; sidebar header 80; avatar 24 (sidebar) / 80 (profile) / logo disc 24–48.

**Fixed widths [M]:** sidebar expanded 248 px (`w-62`), collapsed 52 px (`w-13`), mobile drawer 288 px (`w-72`, max 85vw); left filter rail 320 px; profile column 350 px; interview chat column 400 px; auth card max 448 px; modals `max-w-lg` (512) default, 672 for feedback, 420 for upload, 700 for profile edit; popover menus 192–288 px; landing timeline `max-w-6xl` (1152) with step copy max 230 px.

**Container rules:** the landing uses `container mx-auto` with `px-4 sm:px-6` (hero) and `px-4 sm:px-8 lg:px-16` (sections). The app has no max-width: it fills the viewport.

---

## 6. Layout and Grid System

### 6.1 Application shell **[M]**
```
┌────────────┬──────────────────────────────────────────┐
│ Sidebar    │ [Breadcrumb bar  – rounded panel, 8px gutter] │
│ (panel in  ├──────────────────────────────────────────┤
│ a 8px pad, │ Scroll region (flex-1, min-h-0, overflow-y)   │
│ right      │  page content                                 │
│ border)    │                                               │
└────────────┴──────────────────────────────────────────┘
```
- Root: `height:100dvh; display:flex; overflow:hidden`. Main: `flex:1; min-width:0; display:flex; flex-direction:column`.
- Sidebar wrapper: white, `border-right:1px solid gray-200`, `padding:8px`; inside it the **panel** (`#F9F9F9`, `1px #E5E5E5`, radius 16) fills the height.
- Breadcrumb bar wrapper `padding:8px 8px 0`; the bar itself is a panel with `padding:12px 24px` (8px 12px on phones).
- Scroll region owns scrolling; pages that fit use `height:100%` from `lg` up.

### 6.2 Content layouts **[M]**
1. **Rail + results** (analyzer, job finder): `flex-col lg:flex-row`; left rail `320px`, `border-b` (mobile) → `border-r` (lg), padding 16/24, `gap:20`; right pane `flex:1; min-width:0; background:gray-50/40; padding 16/24; overflow-y:auto`.
2. **Dashboard:** `padding:8px; gap:16`; left column 350 px (stacked on mobile, 2-up at `md`, column at `lg`) + flexible right area with a 2-col grid (`md:grid-cols-2`).
3. **Three-pane list/detail** (simulations): container-query driven — 1 col → 2 cols at container ≥ 36rem → `minmax(240px,290px) | 1fr | minmax(280px,320px)` at ≥ 56rem. Prefer **container queries** (`@container`, `@xl`, `@4xl`, `@6xl`) over viewport queries for content inside panels. **[M]**
4. **Report grid:** 6-column container grid; cards span 2/4/6 at `@2xl`, 3/5/4/7 at `@6xl` (score ring, breakdown, stats, list).
5. **Card grid:** `grid-cols-1 @xl:grid-cols-2 @5xl:grid-cols-3`, `gap:16`.
6. **Benefit row (landing):** `1 → 2 (sm) → 3 (md) → 5 (lg)` columns, `gap:24`.
7. **Footer:** `1 → 2 (sm) → [1.1fr 1fr 2fr 0.8fr] (lg)`, `gap:40`, padding `48/64 × 24/40`.

### 6.3 Alignment **[M]**
Text is left-aligned in the app; centred on landing sections, auth card header, empty states and score tiles. Toolbars: `flex; align-items:center; justify-content:space-between; gap:8–12; flex-wrap`. Pinned bars (footers inside panes) use `shrink-0`, `border-t gray-200`, white.

### 6.4 Z-order **[M]**
`0` decorative backgrounds · `10` landing nav/timeline elements, dropdowns, popovers `z-20/30` · `z-50` modals, scrims, drawer, tooltips. Landing nav is `fixed` and fades out when the hero scrolls off.

---

## 7. Responsive Design Guidelines

Breakpoints are Tailwind v4 defaults **[M]**: `sm 640`, `md 768`, `lg 1024`, `xl 1280`, `2xl 1536`. Container-query breakpoints: `@xl 36rem`, `@2xl 42rem`, `@4xl 56rem`, `@5xl 64rem`, `@6xl 72rem`.

| Range | Behaviour **[M]** |
|---|---|
| `< 768` (phone) | Landing: static stacked hero (no scroll-driven laptops), full-width stacked CTAs (`max-w-sm`), timeline stacks vertically with the nearest-to-centre step active. H1 48px. |
| `< 1024` | Sidebar becomes an **off-canvas drawer** (288px, scrim, Escape closes, auto-closes when widened). A hamburger (`Menu`, 20px) appears at the left of the breadcrumb bar. Rails become stacked sections with `border-b`. Breadcrumb hides all but the last two crumbs (`hidden sm:flex`). |
| `≥ 1024` | Sidebar is a persistent column. It starts **collapsed (52px, icons only)** below 1280 and **expanded (248px)** at ≥ 1280; a panel-toggle button flips it. Rails sit left at 320 px. |
| `≥ 1280` | Sidebar expanded by default. Three-pane grids can open fully. |

Other rules:
- Use `100dvh`, not `100vh`, for full-height shells (mobile browser chrome). **[M]**
- Modals: `max-w-[calc(100%-2rem)]` so a 16px margin always remains; footers stack (`flex-col-reverse`) on mobile and become a right-aligned row at `sm`. **[M]**
- Inputs use 16px text on phones and 14px from `md` (avoids iOS zoom). **[M]**
- Pointer-only affordances (drag gaps) are accompanied by helper copy; swipe gestures exist for the drawer/preview. **[M]**
- Interview layout: video stage `42dvh` on phone, flexible on desktop; chat column full-width below, 400px at `lg`.

---

## 8. Backgrounds, Surfaces, Borders and Shadows

### 8.1 Surface ladder (lightest → darkest) **[M]**
1. `#FFFFFF` canvas, cards, modals, popovers.
2. `#FAFAFA`/`#F9F9F9` panels, list rails, stat tiles, form fields (`gray-50 #F9FAFB` fill on app form inputs).
3. `#F2F2F2` / `gray-100 #F3F4F6` chips, segmented-control track, tab track, hover fills.
4. `#EAEAEA` sidebar hover/active, `gray-200` hover on ghost icon buttons (`/70`).
5. `#252525` ink fills; `#151515` footer; `#000` immersive video stage.

Panels always pair a fill with a border: **`#F9F9F9` + `1px #E5E5E5` + radius 16**.
Cards are **`#FFFFFF` + `1px gray-200` + radius 16** (stat tiles inside them: `gray-50` fill, radius 12, no border).
A results pane sits one step darker than its cards (`gray-50/40` behind `white` cards) so white cards read as raised without shadow.

### 8.2 Radii **[M]**
`rounded-md 6` (tooltips, primitives) · `rounded-lg 8` (small controls, toolbar buttons, tabs, menu rows, tiny badges `rounded 4`) · `rounded-xl 12` (inputs, nav items, buttons in app, chips list rows) · **`rounded-2xl 16` (panels, cards, report sections, chat wrapper uses 3xl)** · `rounded-3xl 24` (modals, chat wrapper) · `rounded-[32px]` (landing section shell) · `rounded-full` (pills, avatars, dots, hero CTAs, chat input, circular media buttons).

### 8.3 Borders **[M]**
1px solid. Default `gray-200`. Dividers: `border-b border-gray-300` inside the sidebar, `gray-100` inside modals and between list rows, `h-px bg-gray-100` as a section divider. Dashed 4px `gray-300` for the landing timeline connector. Left-quote rule: `border-l-2 gray-200`. Strong-outline cards (auth): `border gray-400`. Selected list row: `ring-1 ring-gray-300` + white fill + `shadow-sm` (no border colour change).

### 8.4 Shadows **[M]**
| Token | Value | Use |
|---|---|---|
| `--shadow-xs` | `0 1px 2px 0 rgb(0 0 0 / .05)` | inputs, outline buttons |
| `--shadow-sm` | `0 1px 3px 0 rgb(0 0 0 / .1), 0 1px 2px -1px rgb(0 0 0 / .1)` | selected rows, active segmented option, chat bubbles, cards (primitive) |
| `--shadow-md` | `0 4px 6px -1px rgb(0 0 0 / .1), 0 2px 4px -2px rgb(0 0 0 / .1)` | account popover, card hover |
| `--shadow-lg` | `0 10px 15px -3px rgb(0 0 0 / .1), 0 4px 6px -4px rgb(0 0 0 / .1)` | dialogs, auth card, toasts |
| `--shadow-modal` | `0 8px 32px rgb(0 0 0 / .14)` and `0 8px 24px rgb(0 0 0 / .12)` | large bespoke modals |
| `--shadow-soft` (declared) | `0 2px 8px -2px rgb(15 23 42 / .08)` | available, lightly used |

Rule: **no shadow on resting panels/cards.** Shadows mark *state* (selected, hovered, floating).

### 8.5 Decorative backgrounds **[M]**
- **Paper texture:** a very pale, low-contrast crumpled-marble image, `background-attachment: fixed`, covering the landing page. Recreate with a 2000×1300 JPG/PNG whose luminance varies only between ≈ 93–100 % and tile/cover it; a flat `#FAFAFA` is an acceptable fallback. **[I]**
- **Concentric radial ring background (auth):**
```css
.bg-radial-gray {
  background: radial-gradient(circle at center 90%,
    #FAFAFA 0 40%, #F5F5F5 40% 52.5%, #F0F0F0 52.5% 65%, #EBEBEB 65% 77.5%, #E6E6E6 77.5% 90%);
}
```
  (hard-stop bands, not smooth gradients: five tonal rings fading to the page edge).
- **Orbit dots:** a 100vh square centred at 50% / 90% rotating 12 s linear infinite, containing six 12 px circles `#25252596` placed on three orbits (radius 455, 595, 715 px; two dots each, 120–180° apart). Dots are `pointer-events:none`, `z-index:0`.
- **Frosted card:** `background: rgb(255 255 255 / .8); backdrop-filter: blur(40px)` (`backdrop-blur-2xl`), radius 16, padding 32/32/64/32. Landing nav pills use `#F2F2F2` with `backdrop-blur-sm`.
- **Scrollbars:** thin, `scrollbar-color: #bdbdbd transparent` globally; a `.scrollbar-hide` utility for carousels.
- **Product mockup image:** a dark-bezel laptop frame (rounded black outer, ≈ 28px bezel) containing a screenshot of the app, shown 45vw wide (max 900px).

---

## 9. Component Design Guidelines

### 9.1 App sidebar **[M]**
- Panel: `#F9F9F9`, `1px #E5E5E5`, radius 16, `padding 0 16px` (0 8px collapsed), full height, `justify-content: space-between`, `transition: all 300ms`.
- Header: height 80, `padding-y 20`, `border-bottom 1px gray-300`. Logo = 24px circle `#252525` with a white 4-point "sparkle" glyph; wordmark 16px/600 + tagline 12px `gray-500`. Toggle icon (`panel-left`/`panel-right`, 20px, `gray-500` → `gray-700`).
- Nav list: `margin-top 16`, `gap 4`. Item: `flex; gap 12; padding 8px; radius 12; 14px; colour gray-700`; icon 20px `gray-500`. **Hover and active share one style**: `bg #EAEAEA; color #000`. Collapsed: icon only with a `title` tooltip.
- Footer: `border-top 1px gray-300; padding 8px 0`. User row: 24px avatar circle `gray-300` with initial (12px/600 `gray-700`), name 14px/500, email 12px `gray-500`, both truncated; hover `gray-100`. Click opens a popover (`white, 1px gray-200, radius 12, shadow-md`) with a red (`red-600`) "Log out" row (hover `gray-100`).
- Mobile drawer: same panel at 288px, plus close `X` button, scrim `black/30 blur 1px`.

### 9.2 Breadcrumb bar **[M]**
Panel (as above), `padding 12px 24px`, single row, 14px; crumbs separated by a `/`; last crumb 500 `gray-800`; ancestors `opacity .7`. Landmark: `<nav aria-label="Breadcrumb"><ol>`, `aria-current="page"` on the last item.

### 9.3 Cards **[M]**
- Standard content card: `white; 1px gray-200; radius 16; padding 16–20`; flex column; `gap 12`.
- Titled card: header row `flex; gap 8; margin-bottom 12` with title (14/600/`gray-800`), leading 16px `gray-500` icon, optional right-aligned `aside`.
- Job/listing card: standard card with `padding 20; gap 12`; title 14/600/`gray-800`; meta 12/`gray-500` with 12px icon; location 12/`gray-400`; skill chips; match figure 12/600 `green-600` with trend icon; link "action" 12/500 black, underline on hover. **Hover: `shadow-sm`.**
- Stat tile: `gray-50`, radius 12, padding 16; label = uppercase micro-label with 14px icon; value 24/700/`tabular-nums`/`gray-800`; sub 11px `gray-500`.
- Score ring: 144px SVG, 120 viewBox, r≈52, stroke-width 10, track `stroke-gray-100`, progress in verdict colour, `rotate(-90deg)`, `transition: stroke-dashoffset 700ms`; centred 36px/700 value + 11px/500 `gray-400` caption; verdict pill beneath (`rounded-full; 12/600; px 12 py 4;` soft bg + 700 text).
- Meter bar: height 8, `rounded-full`, track `gray-100`, fill in status colour, min visible width 2 %.
- Section shell for large pages: a rounded white box with a header row, hairline `border-b gray-100`, body, hairline `border-t` footer.

### 9.4 Chips / tags / badges **[M]**
- Skill/interest chip: `rounded-full; bg gray-100 (or gray-50 + 1px gray-200); text gray-600–800; 11–12px; padding 4px 10px`. Wrap with `gap 4–6`.
- Status chip: `rounded` (4px) or `rounded-full`; `10px/600 UPPERCASE`; padding `2px 6px`; solid dark (`gray-800` on white text = "Required"), soft (`gray-100`/`gray-500` = "Optional"), danger solid (`red-600` + white = "Must have"), warning soft (`amber-100`/`amber-700` = "Unverified").
- Landing eyebrow pill: `inline-flex; padding 8px 16px; rounded-full; 14/500`; reference tinted with a primary at 10 %. In a monochrome build use `bg gray-100 text gray-700`. **[R]**
- Live indicator: black pill, white text 14px, with an 8px red pulsing dot (`animate-pulse`).

### 9.5 Lists **[M]**
Group header: 11px/600 uppercase `gray-400` `tracking-wide` at `padding 0 8px 4px`. Rows: `padding 8px 12px; radius 12; title 14/500 gray-900 truncate; meta 12 gray-500 with 11px icon`. Hover `white/70`. Selected: `white + shadow-sm + ring-1 gray-300`. Separator inside requirement lists: `border-b gray-100` (none on last).

### 9.6 Modal / dialog **[M]**
Scrim as §3.3. Content: `white; 1px border; radius 8 (primitive) / 24 (bespoke); padding 24; shadow-lg/modal; centred; gap 16`. Header: title 18/600; description 14 `gray-500`; close `X` 16px at `top 16 right 16`, `opacity .7 → 1`. Bespoke large modals: sticky header (`padding 16–20 24`, `border-b gray-100`, icon + 18/600 title + `X` in a `p-1.5 rounded-xl hover:bg-gray-100` button), scrolling body (`padding 20 24; gap 16`), footer (`border-t gray-100; padding 16 24; right-aligned`). Enter/exit: fade + `zoom-in-95`, 200 ms.

### 9.7 Tooltip **[M]**
`bg #101828/foreground; text white; 12px; padding 6px 12px; radius 6; text-balance`; arrow 10px rotated square radius 2; delay 0; fade + zoom-95 + 8px slide from the trigger side.

### 9.8 Toast **[M]**
Sonner-style: white, `1px gray-200`, `shadow-lg`, radius 12 (`--radius .75rem`), title `gray-900` 600, description `gray-600`, action button `gray-900` fill white text, cancel `gray-100`/`gray-700`, 16px Lucide icons (check-circle, info, triangle-alert, octagon-x, spinning loader).

### 9.9 Tabs / segmented controls **[M]**
- Pill tabs: track `bg gray-100`, `radius 8`, `padding 3px`, height 36; trigger `radius 6; 14/500; padding 4px 8px; flex:1`; active = white + `shadow-sm`. **Auth variant:** each trigger has `1px gray-400` border and active = `#252525` fill + white text.
- Segmented (radio-based): track `gray-100, radius 12, padding 4, gap 4`; option `radius 8; 12/500; padding 6px 8px; centred; flex:1`; inactive `gray-600` (hover `gray-900`); active `white + gray-900 + shadow-sm`; focus ring `2px gray-400` via `:has(:focus-visible)`. Real `<input type=radio class=sr-only>` inside a `<fieldset><legend>`.
- Filter tabs (small): track `gray-100 radius 8 padding 2px`.

### 9.10 Chat / conversation **[M]**
Column wrapper `#F2F2F5` radius 24 inside a white 8–16px frame; header `padding 16 24; border-b neutral-200; icon 20 neutral-500; title 18/600`. Status strip: `#E2E2E5; radius 12; 12.8px; centred; neutral-700`. Bubbles: `radius 12; padding 12; 14px; max-width 85%; shadow-sm`. **User: black fill, white text, right-aligned. Other: white fill, black text, `1px neutral-200`, left-aligned.** Tiny sender label above text: 12/600 at `opacity .7`. Input: pill (`rounded-full`), `1px neutral-300`, `padding 12`, focus ring 2px; send button 40px circle.

### 9.11 Media/immersive controls **[M]**
Control bar: white, `border-t neutral-200`, centred, `gap 16–32`. Circular icon buttons `p-3 rounded-full`; on = black/white, off = `red-500`; primary "talk" button `p-4` with `ring-4`; end call `bg red-600`. Name overlay bottom-left white 18/700; mic indicator bottom-right in a `black/50` circle.

### 9.12 Footer **[M]**
`#151515`, text `gray-300`, `padding 48–64 × 24–40`. Column headers 14px `gray-400` uppercase. Links with 16px leading icons, hover → white. Project links: name white 500 with a 14px `arrow-up-right` `gray-500 → white`, blurb below `gray-400 → gray-300`. Bottom strip: centred 14px `gray-100`, `border-t gray-700`.

### 9.13 Empty & loading states **[M]**
Empty: vertical flex centred, min-height 256, large icon (40–56px) in `gray-300`, 14/500 `gray-300`/`gray-500` message, 12px hint. Loading: `Loader2` icon with `animate-spin`, `gray-400`, 16–32px; step lists show done steps `gray-300 line-through`, current `gray-700 500`, pending `gray-300`.

### 9.14 Timeline (landing) **[M]**
Five columns joined by a `4px dashed gray-300` line at 85 % width, 20px from the top. Each step: 40px circle (`gray-300` inactive → `#252525` active, 700 ms), 32px gap, then title 18/600 `gray-900` and 14px `gray-500` copy (`leading-snug`, max 230px). Active step `scale 1.1, opacity 1`; inactive `scale .95, opacity .6`, `700ms ease-out`. The block pins (`position:sticky; top:0`) while a spacer of `25vh × steps` scrolls.

---

## 10. Buttons and Interactive Elements

### 10.1 Variants **[M]**
| Variant | Spec |
|---|---|
| **Primary (ink)** | `bg #252525; color #fff; 14/500; radius 12 (app) / 8 (marketing "lg") / full (nav CTA); padding 8px 12px (compact) or 8px 16px; icon 15–16px, gap 6`. Hover `#000`. Disabled: `gray-300` bg, `gray-500` text (or `opacity .5`). |
| **Black** (analysis actions) | `bg #000; white; radius 12; padding 10px 20px; hover gray-800`; `mt-auto` pinned to the bottom of a rail. |
| **Outline / secondary** | `white; 1px gray-200; radius 12 (or 8 in toolbars); 14/500 gray-700; padding 8×12 (or 6×10); hover gray-50`. |
| **Ghost** | transparent; hover `gray-100` (nav) / `gray-200 @70 %` (icon buttons). |
| **Link** | 12–14/500 black; `underline-offset 2–4`; underline on hover (or permanent for "retry/clear" actions). |
| **Destructive** | `red-600` fill, hover `red-700`, white text; or red text on white for menu rows. |
| **Success/positive** | `green-600` pill (`rounded-full`), hover `green-700`. |
| **Icon button** | 32/36/40 square, radius 8–12, icon 16–20px `gray-500 → gray-700`; padding `p-1`–`p-1.5` when bare. |

Sizes **[M]:** `sm 32px / px 12`, `default 36px / px 16`, `lg 40px / px 24`; icon-only variants are squares. Landing hero CTAs use `lg` with `text-base/lg` and a trailing `arrow-right` 20px at `margin-left 8`.

### 10.2 Interaction states **[M]** (shared by all controls)
- **Hover:** background step darker/lighter (one gray step), text to full black; list rows to `white/70`; cards `shadow-sm/md`; transition `150 ms` default (`transition-all`/`transition-colors`). Benefit cards additionally `scale(1.03)` over 300 ms.
- **Focus-visible:** `border-color: gray-400/ring` + **3 px ring at 50 % ring colour** on shared primitives; dialog close uses `ring-2 ring-offset-2`; segmented uses `ring-2 gray-400`. **[R]** Use a neutral ring `rgb(37 37 37 / .35)`/`gray-400` (the reference's `--ring` is the dead indigo).
- **Active/pressed:** not distinct in the reference (hover style persists). **[I]** Add `transform: translateY(0.5px)` optional.
- **Disabled:** `pointer-events:none; opacity .5` (primitives) or explicit `bg-gray-300 text-gray-500` (toolbar primary). Cursor `not-allowed` on form inputs.
- **Selected/active:** nav item `#EAEAEA`; tab `#252525` or white-with-shadow; row `white + ring-1 gray-300 + shadow-sm`; filter chip `bg-white shadow-sm`.
- **Invalid:** `border destructive (#E7000B)` + `ring 3px destructive/20`.
- **Loading:** swap icon for `Loader2` (`animate-spin`), keep label ("Analyzing…"), button `disabled`.

---

## 11. Forms and Input Elements

### 11.1 Text input / textarea **[M]**
Two styles coexist; prefer style A for new work, use B for dense filter rails.
- **A (primitive):** `height 36; padding 4px 12px; 1px gray-200 (input token #E5E7EB); radius 6–8; transparent bg; text 16 → 14 at md; shadow-xs; placeholder gray-500; transition color/box-shadow`. Focus: border `gray-400/ring` + 3px ring at 50 %. Selection colour: ink bg, white text.
- **B (app forms):** `width 100%; bg gray-50 (#F9FAFB); 1px gray-200; radius 12; padding 10px 16px; 14px; text gray-700`. Focus: `outline:none; border gray-400 (500 on some)`; `transition`.
- **Search field:** a `<label>` wrapper styled as the field (`flex; gap 8; radius 12; 1px gray-200; white; padding 8px 12px; focus-within: border gray-400`) containing a 15px `gray-400` search icon and a bare transparent input (`14px gray-800`, placeholder `gray-400`).
- **Select:** native `<select>` styled as B with `appearance:none; padding-right 36` and a 16px `chevron-down` `gray-400` absolutely positioned at `right 12`. Custom popover select (Radix-style) uses the same trigger, white popover with `1px gray-200`, radius 12, `shadow-md`.
- **Range slider:** `accent-color: gray-900`.
- **File input:** inline-flex 28px button portion, 14/500, transparent.

### 11.2 Labels and help **[M]**
- Field label (app rail): **11px / 600 / UPPERCASE / `gray-400` / `tracking-wider` / `margin-bottom 6`** (block).
- Field label (modal/profile): 12.8px/400/`gray-400`.
- Primitive label: 14/500/`leading-none`, `gap 8`.
- Helper: 11px `gray-400`, `margin-top 4`.
- Errors: red-500/600 text, 14px/500, below the control; invalid border as in §10.2.
- Vertical rhythm: label→control 6 px; control→control `gap 16` (`space-y-4`); field groups `gap 20` in rails.

### 11.3 Selection controls **[M]**
Mode toggles in rails are full-width buttons (`flex; gap 8; padding 10×16; radius 12; 14/500; 1px border`) — active = `bg #252525` (or black) white text, inactive = white with `gray-200` border and `gray-700` text. Prefer the segmented control for ≤ 4 options.

### 11.4 Form layout **[M]**
Auth: single column `space-y-4`, minimum content height 320 so tabs don't jump, primary button `w-full`. Profile modal: `grid-cols-1 sm:grid-cols-2; gap 16`; long fields span both columns.

---

## 12. Navigation and Information Hierarchy

1. **Level 1 — Primary nav:** vertical sidebar, 5 items, icon + label, 20px Lucide line icons (`layout-dashboard`, `play-circle`, `file-user`, `scan-search`, `briefcase`). Selection is mirrored in the URL (`?tab=`).
2. **Level 2 — Breadcrumb bar:** "Product / Section [/ Subsection]".
3. **Level 3 — Page header:** H1 (20/600) + one-line subtitle (14/`gray-500`) at left, **secondary actions as outline buttons and one primary ink button at right**, wrapping on small screens.
4. **Level 4 — Rail or pane titles** (18/600 + 12 `gray-400` subtitle), then card titles (14/600).
5. **Level 5 — Micro-labels** (11px uppercase) and meta (12px).

Rules: exactly **one primary (ink) action per view region**; the rest are outline/ghost. Counts/results lines are 12 px `gray-500` with `aria-live="polite"`. Back navigation on focused pages is a ghost button with a leading `arrow-left` 16px. Landing nav: two floating pill groups (logo/wordmark left, "Sign in" ghost + "Get started" ink pill right), each `#F2F2F2`, `rounded-full`, `backdrop-blur-sm`, fixed to the top and fading out (`opacity 0, translateY(-24px)`, 500 ms) when the hero leaves the viewport.

---

## 13. Iconography and Asset Guidelines

- **Icon set:** Lucide (line icons). `stroke-width 2` (default), round caps/joins. **[M]**
- **Sizes:** 12 (inline meta), 14–16 (button/inline), 20 (nav, toolbar), 24 (logo glyph), 40–56 (empty states), 64 (video-off overlay). **[M]**
- **Colour:** `currentColor`; nav icons `gray-500`, meta icons `gray-400`, empty-state icons `gray-300`, status icons use the 500 shade of the status hue. **[M]**
- **Brand mark:** a white four-point sparkle stroke on a solid `#252525` circle (also the favicon, 32×32, `r=12` circle in a 24 viewBox, `stroke-width 2`, round caps). Wordmark: 16–18px/500–600 beside it; tagline 12px `gray-500`. **[M]**
- **Avatars:** circles with a 1px `#D5D5D5` border (profile 80px) or `gray-300` fill with an initial (24px).
- **Imagery:** a single product screenshot in a dark laptop frame; no stock photography, no illustrations, no emoji. **[M]**
- **Charts:** Recharts-style; heatmaps/rings in status colours on `gray-100` tracks; labels 10px `gray-500`. **[M]**
- **Category icon + tint pairs** (small 40px rounded tiles with `bg-{hue}-50` and `text-{hue}-500` icons) exist for external-resource lists; use them sparingly. **[M]**
- Icons never carry meaning alone: pair with text or `aria-label`; decorative icons get `aria-hidden`. **[M]**

---

## 14. Animation and Motion Guidelines

| Token | Value | Use |
|---|---|---|
| `--ease-standard` | `cubic-bezier(0.4, 0, 0.2, 1)` | default transition easing **[M]** |
| `--ease-out` | `cubic-bezier(0, 0, 0.2, 1)` | step reveals, hero scroll **[M]** |
| `--dur-fast` | 150 ms | hover/focus colour changes (default) **[M]** |
| `--dur-base` | 200 ms | dialog enter/exit, tooltips **[M]** |
| `--dur-med` | 300 ms | sidebar collapse, card scale, drawer **[M]** |
| `--dur-slow` | 500 ms | nav fade, hero fades **[M]** |
| `--dur-slower` | 700 ms | timeline steps, score ring fill **[M]** |

Patterns **[M]**
- **Dialog/overlay:** scrim fade (200 ms); content `fade + zoom 95 → 100`.
- **Tooltip:** fade + zoom 95 + 8px directional slide.
- **Sidebar collapse:** `transition: all 300ms` width change; labels simply unmount.
- **Hover scale:** benefit cards `scale(1.03)`, 300 ms.
- **Hero scroll choreography:** the product image is triplicated; side copies translate ±(scroll/2 %, max 30 %), all three shrink from scale 1 → 0.6 (`scale = max(0.6, 1 − 0.5·scrollY/500)`, then `−0.2` on the side copies) and rise up to 100 px; the paragraph fades in over the first 200 px of scroll and floats up from 480 px to 340 px. Updates every scroll event with `transition: transform 200ms ease-out`.
- **Timeline:** active step determined by scroll position; 700 ms colour/scale/opacity transitions.
- **Spinner:** `animate-spin` 1 s linear on `Loader2`. **Pulse:** 2 s on the live dot.
- **Orbit:** 12 s linear infinite rotation (auth background).
- **Reorder lists:** drag-to-reorder via spring layout animations (framer-motion `Reorder`). **[M]**
- **Meters:** `transition: stroke-dashoffset 700ms` for rings; `transition` on bar width.

Rules **[R]**: keep app-control motion ≤ 200 ms; reserve ≥ 500 ms for marketing/scroll storytelling; always honour `prefers-reduced-motion` by disabling scroll-driven transforms, spinning orbit and scale hovers (the reference does not).

---

## 15. Interaction States (matrix)

| Element | Rest | Hover | Focus-visible | Active / selected | Disabled |
|---|---|---|---|---|---|
| Primary button | `#252525`/white | `#000` | 3px ring 50 % neutral | same as hover | `gray-300`/`gray-500` or `.5` opacity |
| Outline button | white, `gray-200` | `gray-50` | ring | — | `.4–.5` opacity, no hover |
| Ghost / icon | transparent | `gray-100`–`gray-200/70` | ring | — | `.5` |
| Nav item | transparent, `gray-700` | `#EAEAEA` + black | ring | `#EAEAEA` + black | — |
| List row | transparent | `white/70` | ring | white + `ring-1 gray-300` + `shadow-sm` | — |
| Card | white/`gray-200` | `shadow-sm` (job cards) / scale 1.03 (benefit cards) | — | — | — |
| Input | `gray-50`/`gray-200` | — | border `gray-400` (+ ring on primitives) | — | `.5`, `not-allowed` |
| Tab | `gray-100` track, text black | — | 3px ring + 1px outline | white + shadow (or ink fill) | `.5` |
| Chip (static) | `gray-100` | — | — | — | — |
| Link | black/`gray-800` | underline | ring | — | — |
| Row action (danger) | `red-600` text | `gray-100` bg | ring | — | — |
| Loading | label + spinner, control disabled | — | — | — | — |

Selection text colour: `#252525` background with white text (`::selection`) on inputs. **[M]**

---

## 16. Accessibility and Usability

Confirmed practices **[M]** to carry forward:
- Landmark roles: `nav aria-label="Breadcrumb"`, `role="dialog" aria-modal="true" aria-label` on the drawer, `aria-live="polite"` on result counts and status lines, `aria-current="page"`.
- Icon-only buttons always have `aria-label` ("Open the menu", "Collapse the sidebar"); decorative icons `aria-hidden`.
- Keyboard: Escape closes the drawer and dialogs; segmented controls are real radios (arrow-key navigation); popovers use `aria-expanded`/`aria-haspopup`.
- `sr-only` close labels on dialogs; labels via `<label>`/`<legend>`; focus rings on all controls (3 px, 50 % colour).
- Touch: 32 px minimum control height in the app, 36–40 px primary; inputs 16px on phones.
- Colour is never the only status carrier: each status pairs an icon + a text label ("Met / Partly / Missing").

Requirements **[R]**: body text ≥ 4.5:1; use `gray-500` or darker for any text that carries information; `gray-400` only for placeholders, decorative micro-labels and disabled copy. Add `prefers-reduced-motion` handling. Keep a visible focus ring on dark (`#252525`) buttons (use a 2px white inner + ink outer ring). Provide text alternatives for the product screenshot.

---

## 17. Implementation Guidelines

### 17.1 Token file (drop-in, framework-agnostic)

```css
:root {
  /* colour — see §3 */
  --ink:#252525; --ink-hover:#000; --ink-deep:#151515;
  --surface-page:#fff; --surface-panel:#F9F9F9; --surface-chip:#F2F2F2; --surface-hover:#EAEAEA;
  --surface-field:#F9FAFB; --surface-sunken:rgb(249 250 251 / .4);
  --line-panel:#E5E5E5; --line:#E5E7EB; --line-strong:#D1D5DC; --line-faint:#F3F4F6; --line-focus:#99A1AF;
  --text-strong:#101828; --text:#1E2939; --text-body:#364153; --text-muted:#4A5565;
  --text-subtle:#6A7282; --text-faint:#99A1AF; --text-ghost:#D1D5DC;

  --ok-bg:#ECFDF5;   --ok-fg:#007A55;   --ok:#00BC7D;   --ok-line:#A4F4CF;
  --good-bg:#F0FDF4; --good-fg:#008236; --good:#00C950;
  --warn-bg:#FFFBEB; --warn-fg:#BB4D00; --warn:#FE9A00; --warn-line:#FEE685;
  --bad-bg:#FEF2F2;  --bad-fg:#C10007;  --bad:#FB2C36;  --bad-line:#FFC9C9;

  /* type */
  --font-sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue","Noto Sans",Arial,sans-serif;
  --fs-micro:10px; --fs-label:11px; --fs-xs:12px; --fs-sm:14px; --fs-base:16px; --fs-lg:18px;
  --fs-xl:20px; --fs-2xl:24px; --fs-3xl:30px; --fs-4xl:36px; --fs-5xl:48px; --fs-6xl:60px; --fs-7xl:72px;
  --fw-regular:400; --fw-medium:500; --fw-semibold:600; --fw-bold:700; --fw-extrabold:800;

  /* space (4px base) */
  --sp-1:4px; --sp-2:8px; --sp-3:12px; --sp-4:16px; --sp-5:20px; --sp-6:24px; --sp-8:32px; --sp-12:48px; --sp-20:80px;

  /* shape */
  --r-sm:6px; --r-md:8px; --r-lg:12px; --r-xl:16px; --r-2xl:24px; --r-pill:9999px;

  /* depth */
  --shadow-xs:0 1px 2px rgb(0 0 0 / .05);
  --shadow-sm:0 1px 3px rgb(0 0 0 / .1), 0 1px 2px -1px rgb(0 0 0 / .1);
  --shadow-md:0 4px 6px -1px rgb(0 0 0 / .1), 0 2px 4px -2px rgb(0 0 0 / .1);
  --shadow-lg:0 10px 15px -3px rgb(0 0 0 / .1), 0 4px 6px -4px rgb(0 0 0 / .1);
  --shadow-modal:0 8px 32px rgb(0 0 0 / .14);

  /* motion */
  --ease:cubic-bezier(.4,0,.2,1); --ease-out:cubic-bezier(0,0,.2,1);
  --dur-fast:150ms; --dur-base:200ms; --dur-med:300ms; --dur-slow:500ms; --dur-slower:700ms;

  /* layout */
  --sidebar-w:248px; --sidebar-w-collapsed:52px; --rail-w:320px; --drawer-w:288px;
  --focus-ring:0 0 0 3px rgb(37 37 37 / .25);
}
html { font-family: var(--font-sans); color: var(--text-strong); background: var(--surface-page); }
* { scrollbar-width: thin; scrollbar-color: #bdbdbd transparent; }
```

### 17.2 If using Tailwind CSS v4
The reference **silently lost its token classes** because the CSS variables were declared as raw HSL in `:root` without a `@theme` mapping. If you use Tailwind v4, register tokens so utilities actually exist:

```css
@import "tailwindcss";
@theme {
  --color-ink: #252525;
  --color-panel: #F9F9F9;
  --color-panel-line: #E5E5E5;
  --color-hover: #EAEAEA;
  --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", "Noto Sans", Arial, sans-serif;
}
```
Then write `bg-ink`, `bg-panel border-panel-line`, `hover:bg-hover`. Add a base rule `*,::before,::after{border-color:var(--color-gray-200)}` because v4's default border colour is `currentColor` and un-coloured `border` utilities would otherwise render black. **[R]**

### 17.3 Reference component recipes (plain CSS)

```css
.btn { display:inline-flex; align-items:center; justify-content:center; gap:6px; height:36px; padding:0 16px;
  border-radius:var(--r-lg); font:500 14px/20px var(--font-sans); white-space:nowrap; border:1px solid transparent;
  transition:background-color var(--dur-fast) var(--ease), box-shadow var(--dur-fast) var(--ease); cursor:pointer; }
.btn-primary { background:var(--ink); color:#fff; }  .btn-primary:hover { background:var(--ink-hover); }
.btn-outline { background:#fff; color:var(--text-body); border-color:var(--line); } .btn-outline:hover { background:#F9FAFB; }
.btn-ghost:hover { background:rgb(229 231 235 / .7); }
.btn:focus-visible { outline:none; box-shadow:var(--focus-ring); }
.btn:disabled { opacity:.5; pointer-events:none; }

.panel { background:var(--surface-panel); border:1px solid var(--line-panel); border-radius:var(--r-xl); }
.card  { background:#fff; border:1px solid var(--line); border-radius:var(--r-xl); padding:var(--sp-5); }
.field { width:100%; background:var(--surface-field); border:1px solid var(--line); border-radius:var(--r-lg);
  padding:10px 16px; font-size:14px; color:var(--text-body); outline:none; transition:border-color var(--dur-fast); }
.field:focus { border-color:var(--line-focus); }
.label-micro { font:600 11px/1.4 var(--font-sans); letter-spacing:.05em; text-transform:uppercase; color:var(--text-faint); }
.chip { display:inline-block; border-radius:var(--r-pill); background:#F3F4F6; color:var(--text-muted); font-size:11px; padding:4px 10px; }
.nav-item { display:flex; align-items:center; gap:12px; padding:8px; border-radius:var(--r-lg); font-size:14px; color:var(--text-body); }
.nav-item:hover, .nav-item[aria-current="page"] { background:var(--surface-hover); color:#000; }
```

### 17.4 Build order for a new project
1. Install tokens (§17.1). 2. Build shell: sidebar panel + breadcrumb panel + scroll region (§6.1). 3. Primitives: button, input, select, label, card, chip, tabs/segmented, dialog, tooltip, toast. 4. Layout patterns: rail + results, card grid, container-query report grid. 5. States: loading, empty, error. 6. Marketing: nav pills, hero, timeline, benefit cards, footer. 7. Motion layer and reduced-motion guard.

### 17.5 Stack-independent notes
Component primitives originally used headless accessible primitives (Radix) for dialog, select, tabs, tooltip, label and a variant helper (cva) with `clsx`/`tailwind-merge`. Equivalent headless libraries (or native `<dialog>`, `<select>`, `popover`) are fine; the visuals come from §§3–15, not from the library.

---

## 18. Common Design Mistakes to Avoid

1. **Adding a brand hue.** Do not use indigo/violet/teal for primary buttons, links, focus rings or highlights. Primary = ink `#252525`.
2. **Pure-black surfaces in the app chrome.** Black is for the immersive video stage, user chat bubbles, and the "black" action button only. Sidebar/cards are never dark.
3. **Shadows on resting containers.** Use border + fill. Shadow only for selected/hover/floating.
4. **Wrong radius per tier.** Panels/cards 16, inputs/nav rows/buttons 12, small toolbar buttons and menu rows 8, pills only for chips/avatars/hero CTA/chat input. Do not use 4–6 px on cards or 24 px on small controls.
5. **Heavy type.** Do not set body UI above 14 px or use weights above 600 inside the app; 700/800 are for hero, section headings and big numbers.
6. **Using `gray-400` for essential text.** It's for micro-labels and placeholders.
7. **Un-coloured borders** (resolving to `currentColor`/black). Every border must name a gray.
8. **Different hover styles for nav.** Hover and active are the *same* `#EAEAEA` fill.
9. **Saturated status fills.** Status is always soft-50 background + 600/700 text + 500 icon, not solid saturated blocks (exceptions: "Must have" red chip, destructive button, end-call button).
10. **Dark-mode or gradients on chrome.** Neither exists; the only gradient is the stepped radial rings on the auth background.
11. **Forgetting the 8 px gutter** around floating panels (sidebar, breadcrumb). Panels must not touch the viewport edge or each other.
12. **Viewport-only breakpoints inside panels.** Use container queries for content that lives in resizable panes.
13. **`100vh` on mobile**: use `100dvh`.
14. **Mixing the two input styles in one form.** Choose primitive style A *or* field style B per screen.
15. **Copying the reference's dead tokens** (`text-primary`, `bg-accent`, `--primary-glow`) or its three stray indigo/green/gray-600 pill buttons.

---

## 19. Final Design Consistency Checklist

**Colour**
- [ ] Only `--ink`, grays and the four status hues appear.
- [ ] Every status = icon + text label + soft bg (+ optional 200 border).
- [ ] No raw hex outside the token set; borders always name a gray.

**Type**
- [ ] System sans stack; UI body 14 px; helper 12 px; micro-labels 11 px uppercase `gray-400`.
- [ ] Page title 20/600; rail title 18/600; card title 14/600; hero 60–72/700.
- [ ] Numerals use `tabular-nums`.

**Shape & depth**
- [ ] Panels `#F9F9F9` + `#E5E5E5` + 16 px; cards white + `gray-200` + 16 px; controls 12 px; toolbar buttons 8 px.
- [ ] No resting shadows; selected rows use `ring-1 gray-300` + `shadow-sm`.

**Layout**
- [ ] 8 px gutter around panels; shell uses `100dvh`, `min-h-0`, one scroll region.
- [ ] Sidebar 248/52 px (drawer 288 px < 1024); rail 320 px; collapses at the stated breakpoints.
- [ ] Container queries for in-pane grids; page padding 12–24 px.

**Components**
- [ ] One ink primary action per region; others outline/ghost.
- [ ] Inputs: 14 px text, `gray-50` fill (style B) or transparent (style A), focus border `gray-400`.
- [ ] Labels: 11 px/600 uppercase `gray-400`; helper 11 px `gray-400`.
- [ ] Modals: scrim, 200 ms zoom-fade, close button top-right, `sm:` right-aligned footer.
- [ ] Empty states: centred 40–56 px `gray-300` icon + 14 px message.

**Motion**
- [ ] App controls ≤ 200 ms with the standard ease; marketing 300–700 ms.
- [ ] Scroll-driven effects disabled under `prefers-reduced-motion`.

**Accessibility**
- [ ] Visible 3 px focus ring on every interactive element.
- [ ] `aria-label` on icon-only buttons; landmarks and `aria-live` on result counts.
- [ ] Text that carries information is `gray-500` or darker.

---

### Appendix A — Verified vs. inferred summary

| Area | Status |
|---|---|
| Hex values for ink, panel, chip, hover, chat tints, footer, borders `#E5E5E5`/`#D5D5D5` | **Measured** |
| Tailwind v4 gray/status shades (hex) | **Measured** as oklch from the built CSS; hex is the standard conversion |
| Font stack, type scale, weights, spacing unit, radii, default transition/easing | **Measured** |
| Component class recipes (sidebar, cards, chips, tabs, chat, modals, toasts) | **Measured** from source styling |
| Hero scroll maths, timeline behaviour, orbit geometry | **Measured** |
| Paper-texture luminance range; active/pressed micro-translate; contrast ratios | **Inferred** |
| Reduced-motion handling, neutral focus ring, Inter as optional webfont, monochrome eyebrow pill | **Recommended** (not in reference) |
| Dark mode, hover states on touch devices, error-page design, print styles | **Not present in reference; not specified** |
