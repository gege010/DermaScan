# Design

## Idea

Dermatologists mark skin with gentian violet ink and look at it through a dermatoscope. DermaScan borrows both. Skin is the surface, violet ink marks what matters, and a round lens shows it up close. The logo is one spot ringed with a marker.

The skin is drawn by a shader (`web/src/skin/renderer.ts`), so no patient photo is needed. Visitors choose one of six skin tones, and the hero, guide pictures, body map and panels follow. On the darkest tones the ink turns white to stay readable.

## Tokens

All tokens are at the top of `web/src/styles.css`.

| Token | Value | Use |
| --- | --- | --- |
| `--gentian` | `#43259a` | Actions, links, selection, chart marks |
| `--gentian-deep` | `#2c1770` | Footer, pressed states |
| `--ink` / `--muted` | `#1b1238` / `#5a5370` | Text |
| `--paper` | `#ffffff` | Page |
| `--skin` | chosen tone | Skin surfaces |
| `--skin-wash` | 16% of `--skin` on white | Quiet panels |
| `--danger` | `#b0182b` | Emergency advice and deletion only |

Headings use Familjen Grotesk. Everything else uses Atkinson Hyperlegible Next, which was drawn for readers with low vision. Both ship with the app.

## Rules

- The lens hero is the one bold moment. Other pages stay white and quiet.
- Circles are for skin seen through a lens. Controls are rounded rectangles.
- Skin art is an illustration, and the guides say so. Never present it as a clinical photo.
- Red means "act now". Do not use it for decoration or ordinary validation.
- No small labels above headings, all-caps text, gradients, card shadows or icons used as decoration.
- Motion only answers an action. `prefers-reduced-motion` removes it.
- Body text is 17 px and only captions go below 15 px. Controls are at least 44 px high on touch screens. WCAG 2.2 AA is checked in CI.
- The page works without WebGL: the skin falls back to a flat tone.
