# docs/

Interactive web demos - self-contained HTML files using Three.js.

## Demos

| File | Description |
|------|-------------|
| [`i-know-you-know.html`](i-know-you-know.html) | Decision game: choose gates, flip a coin, send a scout, or walk away. Tracks stats across plays. |
| [`trolley-trap-neural.html`](trolley-trap-neural.html) | Trolley problem variant with ml5.js neural net that learns your choices. |
| [`trolley-trap-roguelike.html`](trolley-trap-roguelike.html) | Roguelike version: procedural tracks, permadeath, score tracking. |

## Run

Open any file directly in a browser - no server needed (loads Three.js / ml5 from CDN).

```bash
# Or serve locally
npx dirjet docs/
# Then open http://localhost:8080/i-know-you-know.html
```

## Tech

- **Three.js r128** - 3D rendering (CDN)
- **ml5.js** - neural net in `trolley-trap-neural.html` only (CDN)
- Vanilla JS, no build step
