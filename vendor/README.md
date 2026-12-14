# Vendored animation libraries

Plain files so the static site needs no build step.

| Library | Version | Files | Used for |
|---|---|---|---|
| GSAP | 3.15.1 | `gsap/gsap.min.js` | Core tweens and timelines |
| ScrollTrigger | 3.15.1 | `gsap/ScrollTrigger.min.js` | Pinning sections, scrubbing animations to scroll |
| DrawSVGPlugin | 3.15.1 | `gsap/DrawSVGPlugin.min.js` | Blueprint lines drawing themselves in |
| MorphSVGPlugin | 3.15.1 | `gsap/MorphSVGPlugin.min.js` | Shapes morphing (event dots → car, blueprint → solid) |
| MotionPathPlugin | 3.15.1 | `gsap/MotionPathPlugin.min.js` | Cars driving along a path, the experience route |
| SplitText | 3.15.1 | `gsap/SplitText.min.js` | Letter-by-letter headline reveals |
| Three.js | 0.187.0 | `three/three.module.js`, `three/three.core.js`, `three/addons/` | The 3D scene: car, environment, post-processing |
| Lenis | 1.3.30 | `lenis/lenis.min.js`, `lenis/lenis.css` | Smooth, "flowy" scrolling, synced with ScrollTrigger |

GSAP and all its plugins are free under GreenSock's standard license. Lenis is MIT.

Load order in HTML:

```html
<link rel="stylesheet" href="vendor/lenis/lenis.css">
<script src="vendor/lenis/lenis.min.js"></script>
<script src="vendor/gsap/gsap.min.js"></script>
<script src="vendor/gsap/ScrollTrigger.min.js"></script>
<script src="vendor/gsap/DrawSVGPlugin.min.js"></script>
<script src="vendor/gsap/MorphSVGPlugin.min.js"></script>
<script src="vendor/gsap/MotionPathPlugin.min.js"></script>
<script src="vendor/gsap/SplitText.min.js"></script>
```

Three.js is MIT licensed. Only the add-ons the site imports are copied, with their dependencies. `three.module.js` and `three.core.js` are minified copies of the npm build.
