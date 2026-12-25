# Black Shores

A calm night shore: deep indigo sky, pale instrument panels with a thin teal light strip on their top edge, violet butterflies, crystal stars and shore flowers.
Every motif is drawn in the page itself.
No game art, logos or icons come from elsewhere.

This file follows the DESIGN.md format: the tokens are in the YAML block below, the reasons in the sections after it.

## Tokens

```yaml
version: alpha
name: Black Shores
description: The night-shore look of the KairoTS catalogue page; scripts/catalogue.py fills docs/catalogue/template.html with it.
colors:
  night0: "#05081a"
  night1: "#0a1030"
  indigo: "#1c2160"
  violet: "#8a78e8"
  lavender: "#b9a7ff"
  blue: "#5f8dff"
  cyan: "#7fe3ff"
  ice: "#c8f2ff"
  silver: "#e4eaf1"
  silver2: "#c6d0db"
  gold: "#ecd59a"
  teal: "#74e0ee"
  teal2: "#3aa9c9"
  slate: "#1a2338"
  focus: "#7fe3ff"
  white: "#f4f8ff"
  shadow: "#05081a"
typography:
  title:
    fontFamily: system-ui
    fontSize: 30px
    fontWeight: 300
    lineHeight: 1.15
    letterSpacing: 0.05em
  body:
    fontFamily: system-ui
    fontSize: 14px
    fontWeight: 400
    lineHeight: 1.45
    fontFeature: '"tnum"'
  label:
    fontFamily: ui-monospace
    fontSize: 11.5px
    fontWeight: 500
    lineHeight: 1.3
    letterSpacing: 0.14em
rounded:
  panel: 4px
  control: 3px
  detail: 10px
motion:
  press:
    duration: 140ms
    easing: cubic-bezier(0.23, 1, 0.32, 1)
  ui:
    duration: 200ms
    easing: cubic-bezier(0.23, 1, 0.32, 1)
  tab:
    duration: 240ms
    easing: cubic-bezier(0.23, 1, 0.32, 1)
```

## Colors

Night blues carry the background, silver carries panels, and dark glass carries the table header.
Teal and cyan carry state: the light strips, the active filter, focus rings and links.
Gold marks values copied from another source.
Red and green are not used.
Every shade keeps the night hue: white is a blue-tinted #f4f8ff, never pure white, and shadows are night0 at low opacity, never black.
The Sakuga effects use the same palette (teal accent, lavender and violet shades), with no pink.
Fades and glows use eased gradients with several stops, so they end without a visible edge.

## Typography

Light system sans for the title, regular for body text, with tabular figures so numbers line up in columns.
Monospace is kept for labels, codes and measurements: column headers, counters and the chart titles.
Code and codes show a slashed zero, and opening quote marks hang outside the text edge where the browser supports it.
Light weights are only used at large sizes, so small text stays readable.
Sentences and counts are 12.5px or larger, in the lighter #aeb9dc on the night blue.

## Motion

Motion follows how often a thing happens.
Filtering, sorting and paging happen many times a visit and change at once.
A tab switch gets a short fade (240ms).
Only the first load gets the full entrance with growing bars and counting figures.
Presses scale to 0.97, the row panel eases in from its row, and hover motion only runs for a mouse.
With reduced motion, movement stops and colour changes and fades stay.
Effects draw on every frame, not on twos, so they run at the display's rate and never below 24 frames a second.
A group that fades in or out (the butterfly, a sunburst ring) fades as one layer, so its overlapping parts never show through each other.

## Views

- One toolbar drives two views: the table, which opens first, and the charts.
  Search, filters and sorting carry over, and the address keeps the choice (`#models`, `#models/charts`).
- Charts are drawn only while their view is open, so typing in the search stays quick.
- Each active filter shows as a tag above the results, and a press on the tag removes it.
- A chart mark that names a group filters by it; a mark that names one entry opens that entry in the table.
- Totals sit in one line of text, not in panels, so the table starts high on the page.

## Components

- Panels: glass over the night, 1px edge, teal strip on the top edge, small corner marks.
- Row name: a button that opens the row's details; links that leave the page sit in the details and in the URL column.
- Charts: wide and narrow panels share a row, and the last row grows to fill the width, so no chart sits beside a gap.
  In a flow chart every node keeps a full label line, however small it is.
- Table: a dark glass header that stays in view while the rows scroll, with monospace labels and a teal rule under the sorted column.
  Rows are quiet zebra stripes with a teal bar on the hovered or keyboard row, and numbers are right-aligned.
- Dropdowns: a Black Shores panel with the moves of Sakuga VFX's select (MIT).
  The trigger squashes, a seam slash and shards mark the open, and rows drop in on a smear frame with speed lines.
  A pick ticks and a ring closes it.
  Family filters take several values, shown as a count badge, and reduced motion turns the effects off.
- Controls: every control shows hover, press, focus and disabled states; focus is a 2px cyan ring.
- Empty result: says which search or filters hid every row, with one button that clears them.
- Button labels stay on one line.
- Chart marks that take keyboard focus keep the 2px cyan ring.

## Page

- The page has a description and a link preview image (docs/catalogue/preview.png, 1200 by 630), which scripts/catalogue.py copies next to the page.
- Full-height parts use svh with a vh fallback, so phone toolbars never cover them.
- Nothing scrolls sideways at the page level; wide tables scroll inside their own panel.

## Sizes

The page changes layout at four widths, read again when the window is resized or turned.

- Phone, under 700px: the four tabs sit in a 2 by 2 grid, the charts stack, and each table row becomes a card.
  Filters, sorting and the column picker open as bottom sheets, and every target is at least 44px.
  A row opens its details in a bottom sheet that closes by Close, Escape or a drag down.
- Tablet, 700px to 1279px: the table keeps fewer columns, the charts sit two or three across, and details open under the row.
- Desktop, 1280px to 1599px: every column shows, the charts sit three across, and details open under the row.
- Wide, 1600px and up: details open in a side panel beside the table.
  The table has the full width until a row is open, and shows the tablet columns while it is.

The Columns button picks the visible columns for the current size and remembers the choice for that size.
A phone held sideways, with a height under 500px, gets the tablet layout with a toolbar that scrolls away.
