# UI & UX Design Guidelines — ChurnIQ

This document codifies the visual design tokens, typography, component patterns, and responsive rules implemented in `churn-frontend/src/app/globals.css`, `layout.jsx`, and `page.jsx`.

---

## 1. Design Philosophy

ChurnIQ uses a **dark-mode-first telemetry aesthetic** tailored for executive analytics and operational triage:
- High-contrast `#f4f7f5` foreground text over obsidian `#050807` surfaces with subtle emerald ambient radial glows.
- Clear semantic risk signaling (**Emerald Green** = Low, **Amber** = Medium, **Crimson Red** = High) so operators identify risk severity in `< 1 second`.
- Zero external heavy UI frameworks or runtime CSS-in-JS libraries—lightweight CSS custom properties + CSS Grid/Flexbox.

---

## 2. Color Tokens (`globals.css` `:root`)

| Token | Hex / Value | Usage |
| :--- | :--- | :--- |
| `--bg` | `#050807` | Primary canvas background with subtle `70px` grid overlay |
| `--panel` | `#0b100e` | Feature cards, pipeline step cards, analytics container |
| `--panel2` | `#101713` | Secondary elevated surfaces |
| `--line` | `rgba(255, 255, 255, 0.09)` | Hairline borders across cards, navbar, app window, footer |
| `--text` | `#f4f7f5` | Primary headings and KPI figures |
| `--muted` | `#9aa59f` | Secondary body copy and metadata labels |
| `--green` | `#16e56d` | Primary brand CTA, active states, Low Risk signal |
| `--green2` | `#0c9d4b` | Secondary green gradient stop |
| `--amber` | `#f5a623` | Medium Risk badge, border glow, and percentage text |
| `--danger` | `#ff4d55` | High Risk badge, border glow, and alert numbers |

---

## 3. Typography (`next/font/local`)

Self-hosted variable `.woff2` fonts stored under `churn-frontend/src/app/fonts/` (`dm-sans-latin.woff2` and `manrope-latin.woff2`), configured via `next/font/local` in `churn-frontend/src/app/layout.jsx` for zero-network offline/CI builds and zero layout shift:

| Role | Font Family | Weights | CSS Variable |
| :--- | :--- | :---: | :--- |
| **Display & Headings / KPIs** | `Manrope` | `500, 600, 700, 800` | `--font-manrope` |
| **Body & Controls / UI Labels** | `DM Sans` | `400, 500, 600, 700` | `--font-dm-sans` |

**Scale Highlights:**
- Hero `<h1>`: `clamp(55px, 6vw, 82px)` / line-height `0.98`, letter-spacing `-4px` (scales to `47px` on `<= 560px`).
- Section `<h2>`: `clamp(40px, 5vw, 62px)` / line-height `1.04`, letter-spacing `-2.5px`.
- Micro labels (`.pill`, `.risk-badge`, `.app-metrics small`): `8px – 11px` uppercase or compact badges. *(Note: raising ultra-small `8px–10px` control/table labels to `11px–12px` is recommended in `TASKS.md` for stronger WCAG readability.)*

---

## 4. Core Component Patterns

### 4.1 Semantic Risk Card (`risk-card risk-{low|medium|high}`)
- **Low (`risk-low`):** Border `rgba(22, 229, 109, 0.35)`, number & badge `--green` (`#16e56d`).
- **Medium (`risk-medium`):** Border `rgba(245, 166, 35, 0.42)`, number & badge `--amber` (`#f5a623`).
- **High (`risk-high`):** Border `rgba(255, 77, 85, 0.42)`, number & badge `--danger` (`#ff4d55`).
- Hero floating card (`.card-one`) mirrors the active risk state via `.status-{low|medium|high}`.

### 4.2 Bento Feature Grid (`.feature-grid`)
- Desktop layout: `grid-template-columns: 1.2fr 0.8fr`, rows `330px 240px`.
- `.image-card` (`02 · Explain`) explicitly enforces `min-height: 330px` so the card never collapses to `0px` when responsive rules switch `.feature-grid` to `grid-template-rows: auto`.

### 4.3 Interactive Workspace Window (`.app-window`)
- Fixed top bar (`.app-top`) showing `ChurnIQ` brand and live status dot (`Live API scored` / `Preview · Ready for FastAPI`).
- Two-column desktop layout (`155px` sidebar + fluid main area, with `.mobile-tabs` below `900px`) covering `Overview`, `Predict churn`, `Batch CSV`, `Analytics`, `Explainability`, and `History`.
- Features real Telco customer quick-loader (`GET /customers`), 1-click persona presets, toggleable **Behavioral Signals (30d)** sliders, risk-colored KPI cards, direction-colored SHAP bars, an inline **What-If Retention Simulator** card (`POST /simulate`), and a Retention Insight modal.

### 4.4 Footer & Social Icons
- Right-aligned flex column (`.footer-right`) with animated SVG icons (`.footer-icon`) for GitHub, LinkedIn, and Email (`translateY(-2px)` + `--green` hover transition), `rel="noreferrer"`, and `aria-label` attributes.

---

## 5. Responsive Breakpoints

| Breakpoint | Behavior |
| :--- | :--- |
| **`<= 1100px`** | Compacts `.hero-orb` width (`450px`) and adjusts floating card offsets |
| **`<= 900px`** | Collapses navbar links into mobile dropdown (`.nav-open`), stacks hero/workflow/analytics to 1 column, hides `.app-side`, changes `.app-metrics` to 2 columns |
| **`<= 560px`** | Tightens section padding (`85px 20px`), scales hero orb (`0.88`), stacks `.interactive-controls` to 1 column, full-width bottom toast |

---

## 6. Implemented UX & Accessibility Standards

1. **Tab Parity & Mobile Switcher:** Both `Overview` and `Predict churn` expose full interactive profile controls and persona presets, and `.mobile-tabs` surfaces tab navigation below `900px` where `.app-side` collapses.
2. **Threshold Consistency:** Client preview heuristic (`scoreCustomer()`) uses the exact `0.25`/`0.50` boundaries enforced by FastAPI, and labels preview vs live Random Forest states explicitly.
3. **Inline Error Recovery:** `predictionError` renders an accessible `.error-banner` (`role="alert"`) with **Retry** and **Dismiss** controls alongside toast notifications.
4. **SHAP Direction Semantics:** Positive `increases_risk` drivers render warm red bars/labels while negative `reduces_risk` drivers render emerald bars/labels.
5. **Contrast & Readability:** Micro-labels, inputs, badges, and metadata copy enforce `10px–12px` sizing on high-contrast dark surfaces.
