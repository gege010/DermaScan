# Design

## Idea

DermaScan follows Google's [Material Design 3](https://m3.material.io) for behaviour and structure, and its own brand for character. Material decides how a control works, how large it is and which colour role it takes. The brand decides which colour, which typeface and one shape.

That shape is the logo: a D made of skin. The thin outer band is the epidermis, the body is the dermis, and the opening is the lens over the spot being checked. The same outline, straight on the left and round on the right, frames every picture of skin. On the home page the logo is large enough to look through.

The skin is drawn by a shader (`web/src/skin/renderer.ts`), so no patient photo is needed. Visitors choose one of six skin tones, and the hero, the pictures, the body map, the skin layers and the spot in the logo follow.

## Logo

| File | Use |
| --- | --- |
| `docs/brand/lockup.svg`, `lockup-white.svg`, `lockup-mono.svg` | Name and mark, on light, on dark, in one colour |
| `docs/brand/mark.svg`, `mark-white.svg`, `mark-mono.svg` | Mark alone |
| `docs/brand/app-icon.svg` | App icon |
| `web/public/` | Favicon (SVG and ICO), Apple touch icon, 192 and 512 px icons, maskable icon |

In one colour the spot becomes an opening. Keep clear space of at least one spot (13/64 of the mark's height) on every side, and do not use the mark below 16 px. Do not tilt it, outline it or recolour the bands separately.

## Tokens

All tokens are at the top of `web/src/styles.css` and keep Material's names.

| Token | Value | Use |
| --- | --- | --- |
| `--primary` | `#004f58` | The main action, selection, chart marks. Petrol is the cool opposite of skin |
| `--secondary-container` | `#d4e6e9` | Tonal buttons, selected rows, active destination |
| `--tertiary-container` | `#ffdbcb` | "See a dermatologist" |
| `--error`, `--error-container` | `#ba1a1a`, `#ffdad6` | Emergencies, errors and deletion only |
| `--surface` to `--surface-highest` | `#f8fafa` to `#dfe3e4` | Page, then containers in steps of tone |
| `--on-*` | paired | Text and icons on the role of the same name, never on another |
| `--skin` | chosen tone | Skin |
| `--xs` to `--xl-plus` | 4, 8, 12, 16, 28, 32 px | Material shape scale |
| `--spatial`, `--effects` | 0.35 s with a slight overshoot, 0.2 s without | Shape and position, colour and opacity |

The colours are tones of one seed, `#00505a`, made with Google's `material-color-utilities`. The typeface is Plus Jakarta Sans, drawn for the city of Jakarta and shipped with the app. Sizes follow the Material type scale, with its emphasized weights for headings.

## Layout

| Window | Navigation | Gutter |
| --- | --- | --- |
| Compact, below 600 px | App bar, and a bar at the bottom with stacked items | 16 px |
| Medium, 600 to 839 px | The same bar with items side by side | 24 px |
| Expanded, 840 to 1199 px | A 96 px rail | 32 px |
| Large, 1200 px and up | A 232 px rail with the full logo and labels | 48 px |

The 119 emergency number stays in the app bar or the rail on every page.

## Components

| Component | Material component | Before | Now | Code |
| --- | --- | --- | --- | --- |
| Buttons | [Buttons](https://m3.material.io/components/buttons/specs) | Two looks, same size everywhere | Filled, tonal, outlined and text by importance. 48 px, or 56 px for the main action. Corners tighten while pressed | `.button` |
| Navigation | [Navigation bar](https://m3.material.io/components/navigation-bar/guidelines), [rail](https://m3.material.io/components/navigation-rail/guidelines) | Text links in a header; the current page was only darker | Icons with labels and a filled pill on the current page | `App.tsx` |
| Choice rows | [Lists](https://m3.material.io/components/lists/specs), checkbox, radio | One round tick for both single and multiple choice | Square checkbox for several, radio for one, in a segmented list | `Choice` |
| Settings that apply at once | Switch | A checkbox that acted at once | A switch | `Choice type="switch"` |
| Short choices | Connected button group | Sliding thumb that scrolled off narrow screens | Separate buttons; the chosen one turns into a pill. Wraps on phones | `Segments` |
| Guide categories | Filter chips | Same control as tabs | Chips that wrap, with a tick on the chosen one | `.chip` |
| Advice level | Progress indicator | Looked like tabs, but could not be tapped | A five-step meter on a card in the colour of the level | `.scale`, `.result-head` |
| Severity | [Slider](https://m3.material.io/components/sliders/specs) | Thin track, round thumb | 16 px track, 44 px handle with a gap, labels at both ends | `LevelSlider` |
| Text fields | Outlined text field | Label above a box | Label set into the outline; the outline thickens on focus | `.field` |
| Search | Search bar | 52 px pill | 56 px bar on a higher surface tone | `.search` |
| Dialog | Basic dialog | Close button next to a cancel button, blurred page | Icon, title, text and two text buttons, cancel first | `Dialog` |
| Saved messages | Snackbar | A line of text that could be off screen | A snackbar that leaves after six seconds | `Snackbar` |
| Complaints | List with images | Nine small globes in a row | A segmented list with picture, name and state | `Symptoms.tsx` |
| Skin pictures | Shape | Floating globes | Windows in the outline of the logo that turn round when chosen | `Skin` |
| Steps | Progress indicator | 4 px bars | 6 px bars with a gap, finished steps are links | `.steps` |
| Guides, journal, privacy | Cards | Loose text and hairlines | Filled cards to open, outlined cards to read | `.guide-grid`, `.entries` |

New components should reuse one of these forms before adding another.

## Rules

- One filled button per view. Everything else is tonal, outlined or text.
- Tone separates surfaces. Shadows belong only to things that float: the lens, the chart tooltip, the snackbar and dialogs.
- Skin art is an illustration, and the guides say so. Never present it as a clinical photo.
- Red means "act now" or "something is wrong". It is never decoration.
- No small labels above headings, all-caps text, gradient text or decorative icons.
- Motion answers an action. The exception is skin fading in when it is ready. `prefers-reduced-motion` removes both.
- Body text is 16 px or larger, supporting text 14 px, and only short labels are 12 px. Targets are at least 48 px. WCAG 2.2 AA is checked in CI.
- Links do not sit inside checkbox rows, because the whole row is the target.
- Icons are Material Symbols Rounded (Apache License 2.0), kept in `components/icons.ts`. Add only the ones in use.
- The page works without WebGL: a gradient in the chosen tone stands in, and also shows while the shader compiles in the background. Without a GPU the skin is drawn at a lower resolution. Pictures are drawn one at a time, and only near the screen.
- The shader has five feature slots (`MAX`). More slots slow the first visit.
