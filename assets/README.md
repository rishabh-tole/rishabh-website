# Assets

The car drawings are traced from photos with `tools/trace_car.py` (adapted from sobl's tracer). Each car has:

- `<name>.svg`: the line drawing, one path per line, outline first then longest first (the page draws them in that order)
- `<name>.webp`: the car in grayscale on black, shown inside the lens

| File | Photo | Author | License |
|---|---|---|---|
| `cars/911-front.*` | [2025 Porsche 992 Turbo S coupes IAA 2025 DSC 1835](https://commons.wikimedia.org/wiki/File:2025_Porsche_992_Turbo_S_coupes_IAA_2025_DSC_1835.jpg) | Alexander-93 | CC BY-SA 4.0 |
| `cars/911-rear.*` | [2025 Porsche 992 Turbo S coupes IAA 2025 DSC 1840](https://commons.wikimedia.org/wiki/File:2025_Porsche_992_Turbo_S_coupes_IAA_2025_DSC_1840.jpg) | Alexander-93 | CC BY-SA 4.0 |
| `cars/918-side.*` | [918 side (14374138534)](https://commons.wikimedia.org/wiki/File:918_side_(14374138534).jpg) | Ben | CC BY-SA 2.0 |

The drawings and cutouts are adaptations, so they carry the same licenses. Credits are in the page footer.

To add a car: cut it out with rembg (`rembg i -m isnet-general-use -om photo.jpg mask.png`), then run
`python tools/trace_car.py photo.jpg mask.png <name>`.
