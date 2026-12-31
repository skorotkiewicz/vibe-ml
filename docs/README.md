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

## Audio

<div style="display:flex; align-items:center; gap:1rem; max-width:500px; padding:1rem; background:#f6f8fa; border-radius:8px; border:1px solid #d0d7de;">
  <img src="https://media.flowmusic.app/assets/d4917e38-3472-4ac3-af66-2ddb6eaf9003.jpg" alt="Who Rigged the Switch?" style="width:80px; height:80px; border-radius:8px; object-fit:cover; flex-shrink:0;">
  <div style="flex:1; min-width:0;">
    <strong style="display:block; font-size:1rem;">Who Rigged the Switch?</strong>
    <span style="color:#656d76; font-size:0.875rem;">corpusant - AI-generated via Riffusion (Lyria 4)</span>
    <p style="margin:0.5rem 0 0; font-size:0.8rem; color:#656d76; line-height:1.4;">A bouncy comedic pop track <em>about the trolley problem games in this folder</em> - neural nets, Three.js, moral dilemmas, and a rigged switch.</p>
  </div>
  <audio id="trolley-audio" src="https://media.flowmusic.app/clips/e6d3a4a7-5aec-4723-a426-b89d34c6b2d4.m4a" preload="none"></audio>
  <button onclick="const a=document.getElementById('trolley-audio'); a.paused?a.play():a.pause(); this.textContent=a.paused?'▶ Play':'⏸ Pause';" style="padding:0.5rem 1rem; background:#0969da; color:white; border:none; border-radius:6px; cursor:pointer; font-size:0.875rem; white-space:nowrap; flex-shrink:0;">▶ Play</button>
</div>

<p style="margin-top:0.5rem; font-size:0.8rem; color:#656d76;">Song page: <a href="https://sekor.eu.org/corpusant-riffusion/e6d3a4a7-5aec-4723-a426-b89d34c6b2d4.html">sekor.eu.org/corpusant-riffusion/…</a></p>
