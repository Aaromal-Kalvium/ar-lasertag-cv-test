# AR Laser Tag · Computer Vision Test Rig

A mobile-first technical prototype that runs multi-person pose estimation **fully on the phone**
in Chrome for Android. It is a measurement rig for the future multiplayer AR laser tag game, not
the game itself.

- Model: **RTMO-s** (MMPose, one-stage multi-person pose, COCO-17), official mmpose ONNX SDK
- Runtime: **onnxruntime-web 1.31.1**, **WebGPU** execution provider with **WASM** fallback
- App: TypeScript + Vite, no framework, no backend
- Privacy: every frame is processed in the page. Nothing is uploaded, recorded or stored.

## What it does

1. Opens the rear camera (`facingMode: environment`) over HTTPS.
2. Runs RTMO-s on letterboxed frames and decodes boxes + 17 keypoints in one forward pass.
3. Draws corner-bracket boxes, a COCO skeleton and per-person confidence.
4. Assigns temporary tracking IDs (SORT-style: constant-velocity prediction + IoU matching).
5. Shows FPS, inference latency, person count and mean confidence in the HUD.
6. Settings: GPU (WebGPU) / CPU (WASM), camera capture size, inference rate, score and keypoint
   thresholds, overlay switches, tracking on/off, optional OSNet appearance matching.
7. Fullscreen + landscape lock button.
8. Exports a JSON performance report (device, runtime, EP, config, summary statistics and every
   timing sample) with a local download. No network request is made.

## Verified facts

### Model export and preprocessing

The shipped graph is the official archive
`rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.zip` from `download.openmmlab.com`. It was
inspected with `onnx` and executed with `onnxruntime` (Python) before being used:

| Item | Value |
| --- | --- |
| Graph | opset 11, 729 nodes, fixed input `input [batch,3,640,640]` |
| Outputs | `dets [batch,N,5]` = x1,y1,x2,y2,score · `keypoints [batch,N,17,3]` = x,y,score |
| NMS | inside the graph (`NonMaxSuppression`, opset 11) |
| Preprocessing | letterbox to 640×640 anchored top-left, pad 114, **raw BGR 0…255**, NCHW float32 (from the SDK's `pipeline.json`: `Normalize(mean=0, std=1, to_rgb=false)`) |
| Decoding | filter `score >= threshold`; every other row is already NMS-filtered; coordinates divided by the letterbox ratio |

Reference run on `test_coco.jpg` (also shipped): **5 people** at score ≥ 0.5 with scores
0.987 / 0.981 / 0.980 / 0.973 / 0.778. The app's **Still-image self-test** re-runs the same photo in
the browser and compares the boxes against that reference (`IoU ≥ 0.5`).

### Browser results (measured, cloud Chrome VM)

| Path | Self-test | Inference |
| --- | --- | --- |
| WebGPU (SwiftShader in that VM) | PASS, 5/5 reference people | 1207 ms |
| WASM, 4 threads | PASS, 5/5 reference people | 1569 ms |
| WASM, 1 thread | PASS, 5/5 reference people | 866 ms |

The decoded scores from the WebGPU run match the Python reference to three decimals
(0.987, 0.981, 0.980, 0.973, 0.778), so preprocessing and decoding are correct. The camera path was
exercised with a canvas capture stream: 5 people, stable IDs across frames, 0.95 mean confidence.

These timings come from a shared VM with a software GPU, **not** from the iQOO Neo 10R. No
performance claim is made for the target device; use the in-app report there.

## Technical blocker: model resolution is fixed

RTMO-s is exported at a fixed 640×640 input. Changing the model size is not a UI decision: the RTMO
head builds positional encodings from a compile-time feature grid. Changing the graph input to
dynamic H/W and running it at 384 and 512 fails inside ONNX Runtime:

```
Add node 'Add_158': Attempting to broadcast an axis by a dimension other than 1. 144 by 400
```

The weights are shape-locked. Therefore the app fixes the graph input at 640×640 and exposes:
- **camera capture size** (640×480 / 1280×720 / 1920×1080) — the stream that is letterboxed into the model, and
- **inference rate** (1…30 Hz).

Both change real work per second. Re-exporting the model at another resolution would require
retraining or a new mmpose/mmdeploy export, not a runtime option.

## WebGPU details

`onnxruntime-web`'s WebGPU EP does not implement `NonMaxSuppression`, `TopK` or `ConstantOfShape`,
which the end2end graph needs. The engine passes those node names as `forceCpuNodeNames`
(`src/engine.ts`) so only the head runs on the CPU and the rest on the GPU. If the session or its
warm-up run fails or takes longer than 25 s, the engine recreates the session on WASM and shows the
reason in Settings. `?threads=N` overrides the WASM thread count.

Note: the Vite **dev server** cannot serve the Emscripten glue module that onnxruntime fetches with a
dynamic `import()`, so a small middleware in `vite.config.ts` serves `/ort/*` raw. Use
`npm run build && npm run preview` for real measurements.

## Tracking and appearance matching

- `src/tracker.ts`: SORT-style tracker. Constant-velocity prediction with damping, greedy IoU
  matching (gate 0.15), tracks survive 45 missed frames, IDs are temporary and monotonic.
- `src/reid.ts`: OSNet x1.0 (torchreid / deep-person-reid weights, Qualcomm AI Hub ONNX export).
  Verified contract: input `[1,3,256,128]` RGB 0…1 (ImageNet normalisation is folded into the graph),
  output `[1,512]` already L2-normalised. Cosine similarity ≥ 0.55 can revive a lost ID and joins the
  association cost with weight 0.45. Runs at most once per second for up to four people, on WASM.

This is not a full BoT-SORT port: there is no camera-motion compensation and no two-stage
high/low-score association.

## Repository contents

The model weights, the ONNX Runtime WASM binary and the COCO test photo are **not** in this
repository (size). `npm install` provides the WASM binary. For the model and the photo, download
the official SDK archive and unzip it so that the graph sits at
`models/rtmo-s/end2end.onnx`, then put `test_coco.jpg` from the MMPose test data at
`models/test_coco.jpg`:

```bash
curl -LO https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.zip
unzip -o rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.zip -d models/rtmo-s
```

`package-lock.json` is not committed either; `npm install` creates it.

## Run, build, deploy

```bash
npm install
npm run assets        # copy model + WASM into public/ as chunks (< 25 MiB each)
npm run dev           # dev server on :3000 (COOP/COEP enabled)
npm run build         # typecheck, assets, vite build, remove unused 27 MB wasm asset
npm run preview       # serve the production build on :3000
```

Deploy target: `worker/index.js` serves `dist` and adds
`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`, which
enables `SharedArrayBuffer` for multi-threaded WASM. Manifest: `site.json`.

Large files are split because Cloudflare Workers static assets cap each file at 25 MiB: the 38 MB
graph becomes two parts, the 28 MB JSEP WASM becomes two parts. The loader concatenates them in
memory; no server-side assembly is needed.

## Assets and licences

- RTMO-s ONNX: MMPose (Apache-2.0) — `download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/`
- onnxruntime-web (MIT)
- OSNet x1.0 ONNX: torchreid/deep-person-reid weights (MIT), Qualcomm AI Hub export
- `test_coco.jpg`: MMPose test asset (COCO image)

## Known limits

- IDs are frame-to-frame; occlusion longer than 45 frames creates a new ID unless OSNet is on.
- No depth, no metric distance, no hit registration — those belong to the game, not this rig.
- Fullscreen/orientation lock and rear-camera behaviour depend on the browser; both are attempted
  with graceful fallback.
