# Assets

The car drawings are traced from photos with `tools/trace_car.py`: L0 smoothing flattens reflections, Canny finds the edges, and short or low-contrast strokes are dropped. Wheels are not traced; the page draws them (`data-rim`) so they can roll. Each car has:

- `<name>.svg`: the line drawing, one path per line, outline first then longest first (the page draws them in that order)
- `<name>.webp`: the car in grayscale on black, shown inside the lens

| File | Photo | Author | License |
|---|---|---|---|
| `cars/911-front.*` | [2025 Porsche 992 Turbo S coupes IAA 2025 DSC 1835](https://commons.wikimedia.org/wiki/File:2025_Porsche_992_Turbo_S_coupes_IAA_2025_DSC_1835.jpg) | Alexander-93 | CC BY-SA 4.0 |
| `cars/911-profile.*` | [2025 Porsche 992 Turbo S coupes IAA 2025 DSC 1837](https://commons.wikimedia.org/wiki/File:2025_Porsche_992_Turbo_S_coupes_IAA_2025_DSC_1837.jpg) | Alexander-93 | CC BY-SA 4.0 |
| `cars/918-side.*` | [918 side (14374138534)](https://commons.wikimedia.org/wiki/File:918_side_(14374138534).jpg) | Ben | CC BY-SA 2.0 |
| `cars/carreragt.*` | [Porsche Carrera GT (47171)](https://commons.wikimedia.org/wiki/File:Porsche_Carrera_GT_(47171).jpg) | Calreyn88 | CC BY-SA 4.0 |
| `cars/gt3rs.*` | [2023 Porsche 992 GT3 RS SCD 24](https://commons.wikimedia.org/wiki/File:2023_Porsche_992_GT3_RS_SCD_24.jpg) | MrWalkr | CC BY-SA 4.0 |
| `cars/taycan.*` | [2020 Porsche Taycan Turbo S (21742)](https://commons.wikimedia.org/wiki/File:2020_Porsche_Taycan_Turbo_S_(21742).jpg) | Calreyn88 | CC BY-SA 4.0 |
| `cars/dakar.*` | [2023 Porsche 911 Dakar 3](https://commons.wikimedia.org/wiki/File:2023_Porsche_911_Dakar_3.jpg) | Calreyn88 | CC BY 4.0 |
| `cars/356.*` | [Porsche 356 Speedster 4](https://commons.wikimedia.org/wiki/File:Porsche_356_Speedster_4.jpg) | Calreyn88 | CC BY-SA 4.0 |

The drawings and cutouts are adaptations, so they carry the same licenses. Number plates in the Taycan and Dakar photos were blanked before tracing (the optional boxes argument). These credits live here rather than on the page. Tracing used the 3840px versions of each photo; the lens images are kept up to 3200px wide.

To add a car: cut it out with rembg (`rembg i -m isnet-general-use -om photo.jpg mask.png`), then run
`python tools/trace_car.py photo.jpg mask.png <name> --wheels '[[cx, cy, rx, ry, deg], ...]' [--erase '[[x0, y0, x1, y1], ...]'] [x0,y0,x1,y1 ...]`.
The wheel ellipses are the rims, in drawing units; put the same list in the page's `data-wheels`, and the spoke pattern in `data-rim` (`"<spokes> single|y <hub width> <rim width>"` or `"hubcap"`). `--erase` drops strokes inside boxes (reflections in glass, stickers); the plain boxes blank number plates before tracing.

## Detailed sketch (911-front)

`tools/sketch_car.py spec.json photo.png mask.png name` mixes two layers:
hand-placed structure curves from `tools/cars/<name>.json`, snapped to the
photo's edges (class `s`), and fine detail from an XDoG filter run on an
L0-smoothed photo, skeletonised, linked and smoothed (class `d`). Inside the
rims it uses a flow-based DoG (`tools/fdog.py`) instead, which draws straighter
spokes, and writes those strokes to `<name>.wheels.json` so they turn.
`quiet` boxes in the spec keep only long strokes in busy areas like lamps and glass.

All seven cars now use `sketch_car.py` with `--hi`. Their specs are in `tools/cars/`:
the six newer ones have no hand curves (the outline comes from the mask), and
`quiet` boxes calm textured areas like carbon bonnets, grille mesh and reflections.
Plates are blanked in the photo before tracing. Each car's `<name>.wheels.json` holds
its own traced spokes, loaded by the page through `data-art` (no more `data-rim`).

`911-profile` is the same car side-on. The page opens on it, then it turns into
`911-front` as the drawing sheet comes in: each turn squashes the drawing sideways
while its detail draws out, and the next car widens back in as it draws. Every
project car turns in and out the same way.
