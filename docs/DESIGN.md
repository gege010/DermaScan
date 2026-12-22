# Design

## Idea

A white studio with one subject: skin. The interface around it stays neutral and quiet, so the only colourful material on a page is the skin itself, lit like a product. A dermatoscope lens shows it up close. The single accent is gentian violet, the ink clinicians mark skin with. The logo is a violet lens ring around a globe of skin.

The skin is drawn by a shader (`web/src/skin/renderer.ts`), so no patient photo is needed. Visitors choose one of six skin tones, and the hero, the globes, the body map, the skin layers and the logo follow.

## Tokens

All tokens are at the top of `web/src/styles.css`.

| Token | Value | Use |
| --- | --- | --- |
| `--gentian` | `#4a2bc2` | Actions, links, selection, chart marks |
| `--gentian-wash` | `#efecfb` | Selected tiles, "when to see a doctor" |
| `--ink` / `--muted` | `#17141f` / `#605c6b` | Text |
| `--paper` / `--mist` | `#ffffff` / `#f5f4f7` | Page, and the one quiet surface on it |
| `--danger` | `#b9152d` | Emergency advice, errors and deletion only |
| `--skin` | chosen tone | Skin |
| `--r-s`, `--r-m`, `--r-l` | 14, 22, 32 px | Fields, tiles, panels. Controls are full pills |
| `--quick`, `--calm`, `--ease` | 0.18 s, 0.42 s, ease out | Feedback, and things that move |

The typeface is Mona Sans, shipped with the app. Headings are weight 600 with tight tracking; hierarchy comes from size and grey, not from more weights or colours.

## Components

| Component | Form | Code |
| --- | --- | --- |
| Primary and secondary button | Violet pill, neutral pill | `.button`, `.button.quiet` |
| Tabs, filters, short single choices, advice level | One track with a sliding thumb | `Segments` in `Controls.tsx` |
| Checkbox and radio lists | Grouped rows with a round tick | `Choice` in `Controls.tsx`, `.group` |
| Complaint, guide, journal entry | A small globe of skin showing the condition | `Skin` |
| Severity | A slider beside skin that reddens | `LevelSlider` |
| Body map | A softly lit figure; the chosen part turns violet | `BodyMap` |
| Answers | One sentence that fills in, ready to read to a doctor | `Story` |
| Skin layers | A cross-section; other layers fade back | `Layers` |
| Journal chart | One line, soft fill, and a tooltip that follows the pointer | `LevelChart` |

New components should reuse one of these forms before adding another.

## Rules

- The lens hero is the one bold moment. Everything else is white space, type and globes.
- Circles are skin or the lens. A panel is `--mist` without a border or shadow. Shadows belong only to things that float: the thumb, the tooltip, the hero note, dialogs and the lens.
- Skin art is an illustration, and the guides say so. Never present it as a clinical photo.
- Red means "act now" or "something is wrong". It is never decoration.
- No small labels above headings, all-caps text, gradient text or decorative icons.
- Motion answers an action. The exception is skin fading in when it is ready. `prefers-reduced-motion` removes both.
- Body text is 17 px. Controls are at least 44 px high. WCAG 2.2 AA is checked in CI.
- Links do not sit inside checkbox rows, because the whole row is the target.
- The page works without WebGL: a CSS globe in the chosen tone stands in, and also shows while the shader compiles in the background. Without a GPU the skin is drawn at a lower resolution. Pictures are drawn one at a time, and only near the screen.
- The shader has five feature slots (`MAX`). More slots slow the first visit.
