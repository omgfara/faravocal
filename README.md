# faraVocal

AI uklanjanje vokala i izdvajanje glasa. Radi u cijelosti u pregledniku (UVR MDX-Net Kim_Vocal_2 + onnxruntime-web), bez servera.

## Objavljivanje na GitHub Pages
1. Napravi repozitorij i ubaci `index.html`, `engine.js`, `enhance.js`, `README.md` i folder `models`.
2. Preuzmi `Kim_Vocal_2.onnx` (link u `models/LEGGIMI.txt`) i stavi ga u `models/`. Fajl je 66,8 MB, pa ga ubaci preko `git` (web upload prima do 25 MB).
3. Settings → Pages → Deploy from a branch → `main` / root.

Model ima nejasnu licencu (UVR ga distribuira bez nje), pa provjeri uslove prije komercijalne upotrebe.
