# MedCoFuse VQA: design

This document goes through how the project works and why it is built this way. The
app's code is in `MedCoFuse-VQA/`, the training code in `notebooks/`.

## Overview

```
TRAINING (Google Colab, T4 GPU)
  notebooks/MedCoFuse_VQA_v3.ipynb     classifier ──┐
  notebooks/MedCoFuse_VQA_v6.ipynb     writers    ──┼──► Google Drive: export/
  notebooks/MedCoFuse_VQA_v7_1.ipynb   Stage R    ──┘          │
                                                               ▼
BUILDING THE APP (notebooks/MedCoFuse_App_v7_1.ipynb)
  tools/build_bundle.py    ──► models/v7_1/   bundle.json, weights/*.safetensors,
                                              answers.json, text_encoder/, samples/
  tools/package_app.py     ──► MedCoFuse-VQA_v7_1_app.zip
                                                               │
                                                               ▼
THE APP (any computer, CPU)
  Start on Windows.bat / start.sh
    └─ launch.py                private venv, pinned libraries
         └─ server.py           App + Handler (HTTP, JSON API)
              └─ medvqa/engine.py    Engine  ◄── reads models/v7_1/
                   └─ medvqa/model.py    MedCoFuseV3
  static/index.html + app.js    the page, in the browser
```

### Training: `notebooks/`

Each notebook is one self-contained Colab run that saves its finished runs to Google Drive and reuses them, so later
versions build on earlier ones instead of retraining. The final model combines:

- **v3** (`MedCoFuse_VQA_v3.ipynb`): the network and the classifier, trained once per backbone (ConvNeXt-S and
  EfficientNetV2-S) on SLAKE, VQA-RAD and PathVQA together, after a pretraining stage on radiology image–caption
  pairs (Stage 0).
- **v6**: an "answer writer" on top of the frozen v3 models.
- **v7 / v7.1** (`MedCoFuse_VQA_v7_1.ipynb`): Stage R, which fine-tunes the v3 models on VQA-RAD's official release.
  Its cell 20 writes `export/`: `predictors.json` (which checkpoint and ensemble weights each benchmark uses), the
  answer list and `test_predictions.csv`.

v1/v2 (a medical foundation model, replaced; decision 1), v4 and v5 (calibration and data experiments that did not
beat v3) are kept for the record.

Inside a notebook, the cells follow the pipeline:

- **Data (cells 2–5).** `load_slake`, `load_vqarad` and `load_pathvqa` read the datasets from Hugging Face. `norm_text`
  and `norm_answer` normalise questions and answers. `letterbox` trims uniform borders and pads each image to a square.
  `ImageStore` keeps all images in one memory-mapped file (see the second challenge).
- **The network (cell 8, `MedCoFuseV3`).** It is copied line for line into `MedCoFuse-VQA/medvqa/model.py`:
  1. The image goes through a timm backbone (`make_backbone`). Its last two feature maps (1/16 and 1/32 of the image)
     become tokens with 2-D sine positions (`sincos_2d`).
  2. The question goes through BERT. A learned dataset token (`ds_tok`) is put in front of it, so one network can
     answer in each benchmark's style.
  3. A `QuestionRoutedResampler` reads the image with 64 learned latents. The question conditions the latents (FiLM)
     and also decides, through a softmax "scale gate", how much fine versus coarse detail to use.
  4. Four `CoAttentionLayer`s let question and image attend to each other.
  5. `answer_head` pools the result and compares it, by cosine similarity, with one answer anchor per answer in the
     training vocabulary. An anchor is an MLP of BERT's embedding of the answer's text, plus a free vector. A small
     router (`type_head`) decides whether the question is yes/no or open.
- **Training (cell 10).**
  - `vqa_loss`: cross-entropy with frequency-adaptive margins (rare answers get a larger margin) and label smoothing.
  - `counterfactual_pairs` adds my ranking loss. It pairs the same question about two images with different answers,
    and two questions about one image, and pushes each image's own answer above the other's. `ImageGroupSampler`
    builds batches of images with several questions each, so such pairs exist inside a batch.
  - `SAM` (sharpness-aware minimisation) is applied every second step, to fit a T4.
- **Stage 0 (cells 10c–10d, `pretrain_backbone`).** It pretrains on 60 k ROCOv2 radiology images with three losses:
  image–caption contrast, masked caption words predicted through the VQA fusion stack, and medical concept prediction.
  `vqa_eval_hashes` and `min_hamming` first remove ROCOv2 images that are near-copies of VQA test images.
- **Stage R and the ensemble.** Stage R (cell 12b, `run_stage_r`) adds `twin_agreement`, a symmetric-KL loss between
  twin questions (see the challenge). Cell 13's `choose_weights` picks each benchmark's ensemble weights on validation
  only.

### Building the App: `MedCoFuse-VQA/tools/`

- **`build_bundle.py`** turns an export into a bundle. `write_bundle` writes `bundle.json`: per benchmark, the
  checkpoint for each backbone, the ensemble weights, the test-time augmentation flags, the library versions and the
  network settings. Then `load_test` and `evaluate` answer every test question with the app's own engine, and
  `compare_with_notebook` checks the result against the notebook's `test_predictions.csv`. `pick_cases`, `verify` and
  `add_reliance` choose sample cases, re-ask them from the saved image file in float16 and
  float32, and write `samples/samples.json` and `SAMPLES.md`.
- **`make_portable.py`** (`convert_checkpoint`) converts the notebook's PyTorch checkpoints to `.safetensors` and
  checks that every tensor survived. **`package_app.py`** puts the app, the bundle and the launchers into the zip.
  **`publish.py`** can upload the same bundle to Hugging Face, where `medvqa/hub.py` downloads it.

### The server: `MedCoFuse-VQA/server.py`

`main()` parses the options and builds an `App`, which owns the `Engine`. It loads the bundle in a background thread
(`_load_now`, `_run`), so the page can open and show *Loading model* at once. After loading, `Engine.warmup` computes
the sample images' backbone features ahead of time. `Handler` (a `BaseHTTPRequestHandler`, served by
`ThreadingHTTPServer`) implements a small JSON API:

| Route | What it does |
|---|---|
| `GET /`, `GET /static/<file>` | The page and its CSS/JS, sent with `Cache-Control: no-store`. |
| `GET /api/status` | Loading state, device, the model's datasets, ensembles and benchmark results (`App.status`). |
| `GET /api/samples`, `GET /api/samples/<i>/image` | The sample cases and their images. |
| `POST /api/images` | The raw bytes of an upload (name in the `X-Filename` header). Returns an `image_id` and two picture URLs. |
| `GET /api/images/<id>/display`, `.../input` | The image as shown, and the square picture the network receives. |
| `POST /api/ask` | `{image_id, question, dataset, reference}`. Returns the answer, its confidence, the alternatives, each network's answer, and both heat maps. |
| `POST /api/reliance` | The same question asked about unrelated images. |
| `POST /api/model` | Switch bundles (refused with 403 in `--public` mode). |

Every handler runs inside `_guard`, which turns an `EngineError` into a readable JSON error. The inference routes
also go through `_queued`, which answers 503 ("busy") when more than `MAX_WAITING` (8) requests are waiting.

### The engine: `MedCoFuse-VQA/medvqa/engine.py`

- **`PreparedImage`** repeats the notebook's preprocessing exactly:
  - `decode_image` (and `_decode_dicom` for DICOM) and `to_rgb8` decode the upload;
  - `trim_uniform_borders` crops uniform borders;
  - the image is padded with black to a 416-pixel square and resized to 384.
  It also records where that square lies on the original picture (`overlay_box`, `content_box`), so the page can draw
  the heat maps back on the full image.
- **`Engine.load_bundle` / `_load`** build the two networks once. **`_use`** swaps checkpoints in only when a question
  needs another benchmark's weights. **`_fit_answers`** pads the older checkpoints' answer heads so they fit the v7.1
  answer list (see decision 5).
- **`_features`** caches backbone features by checkpoint,
  image hash and augmentation view. A second question about the same image is therefore fast.
- **`_ensemble`** runs each network of the benchmark's ensemble. `combine` averages their log-probabilities with the
  ensemble weights, and `decide` lets the router pick the yes/no branch or the open branch and takes that branch's best
  answer. 
- **`ask`** adds the heat maps (`_maps`):
  - *Attention* comes from `MedCoFuseV3.relevance`: the pooling attention over latents, times the latents' attention
    over image locations, mixed by the scale gate.
  - *Grad-CAM* takes `torch.autograd.grad` of the chosen answer's log-probability with respect to the backbone feature
    maps.
- **`reliance`** asks the same question about up to four other sample images of the same domain
  (`_counterfactuals`) and reports how much the answer's probability drops.
- `RLock` serialises inference.

### The page: `MedCoFuse-VQA/static/`

`index.html` lays out three columns: the sample cases and upload, the image viewer, and the question and answer. The
script, `app.js`, is plain JavaScript with no build step. It keeps all state in one object, `S`. `refreshStatus` polls
`/api/status` while the model loads. `uploadBlob` and `askQuestion` call the API; `renderResult` draws the answer card
and its confidence ring, and `loadReliance` fills in the image-reliance line afterwards. `drawOverlay` paints the heat
map: it colours the model's coarse grid with an inferno-like palette (`LUT`), fades weak values (`alphaOf`), and lets
the canvas scale it up smoothly. `renderDomains` and `autoDomain` handle the *Image type* buttons. `parseDeepLink` and
`runDeepLink` open `?case=…&q=…` links. `app.css` defines the look with CSS variables.

### The launchers: `MedCoFuse-VQA/launch.py` and friends

`Start on Windows.bat` and `start.sh` look for an installed Python 3.11–3.13. If there is none, they download a
private one with uv, then run `launch.py`, which uses only the standard library:

- `make_env` creates a virtual environment in a per-user folder;
- `plan` chooses the PyTorch build (CPU, CUDA with `--gpu`, or the last build for Intel Macs) and pins timm and
  transformers to the versions in `bundle.json`;
- `setup` installs them once;
- `free_port` picks a port, and `server.py --open` starts the app.

## Key design decisions

### 1. Standard ImageNet backbones and my own pretraining

**Choice.** ConvNeXt-S and EfficientNetV2-S (ImageNet-21k) and BERT-base, plus my own medical pretraining stage
(Stage 0, on ROCOv2).

**Alternatives.** My first two versions (`MedCoFuse_VQA.ipynb`, `_v2`) used BiomedCLIP and PubMedBERT, encoders
pretrained on millions of biomedical image–caption pairs. The best published results also start from such encoders
(PMC-CLIP, BiomedCLIP) or from large vision-language models.

**Why.** I wanted the model to be my own work and not someone else's medical model, and it had to
train on a free Colab T4 (12.7 GB RAM, 15 GB GPU). 

**Tradeoff.** Accuracy. My results were near the state-of-the-art results published this year on SLAKE (86.0 vs my 83.6)
and PathVQA (65.6 vs 63.5), but they all used models built on large medical image–text pretraining.

### 2. Answers as a choice among known answers

**Choice.** The network scores every answer seen in training, through answer anchors, and picks the best one.

**Alternative.** A decoder that writes the answer word by word, which could also produce answers never seen in
training. I built and tried one: v6's `AnswerWriter`, a 4-layer decoder on top of each frozen v3 model, with three
training signals of my own. Its decision rule (cell 15) could keep the classifier's answer, re-rank its top five, or
write a new answer, and it was tuned on validation.

**Why.** The writer never wrote a correct new answer: 0 of 658 on the test set. Validation therefore chose "never
write", and the writer only re-ranked the classifier's top five, which gained about half a point. The app ships the
classifier alone. It is simpler, needs no beam search on a CPU, and its answers are identical to the notebook's
classifier.

**Tradeoff.** The model can't name anything outside its training answers. The README warns that, for example, it can confirm "Is carcinoma
present?" far better than it can name a pathology diagnosis.

### 3. One predictor per benchmark, chosen with the *Image type* buttons

**Choice.** Each benchmark has its own predictor: a checkpoint per backbone, ensemble weights and a dataset token.
For example, PathVQA weights the two networks 0.75/0.25, and VQA-RAD uses the Stage R models trained on the split
papers use. The user picks the predictor with the three *Image type* buttons.

**Alternatives.** One merged model for everything, or automatic routing.

**Why.** Validation chose different checkpoints and weights for each benchmark. The benchmarks also ask in different
styles: clinicians' wording in VQA-RAD, templated questions in SLAKE, caption-derived questions in PathVQA. A
classifier that guesses "SLAKE or VQA-RAD" from a radiology image would be unreliable, because both contain CT, MRI
and X-ray.

**Tradeoff.** The user has to choose, though sample cases set the button themselves. For uploads, `autoDomain` in `app.js`
measures the image's colourfulness on a 48×48 canvas: stained slides and specimen photos are coloured, scans are
greyscale. It switches between Radiology and Pathology only when the image is clearly one or the other, and says so
under the buttons.

### 4. Python's standard-library HTTP server and plain JavaScript

**Choice.** `http.server.ThreadingHTTPServer` with a hand-written `Handler`, and one `app.js` file.

**Alternatives.** Flask or FastAPI on the server; React or Vue for the page.

**Why.** The app is meant to be downloaded and double-clicked by people who don't program. With no web framework,
the only installs are PyTorch, timm and transformers, which the model needs anyway. No build step means the files in
`static/` are exactly what the browser runs. The same `server.py` runs unchanged on a laptop, in Colab, in Docker and
as a Hugging Face Space (`--public`).

**Tradeoff.** I wrote by hand what a framework provides: the routing in `do_GET` and `do_POST`, JSON parsing and
errors (`_json_body`, `_guard`), the upload size limit, and the busy queue (`_queued`). The page's rendering is
manual, rebuilding HTML strings and escaping them with `esc`.

## Challenges I overcame

### VQA-RAD: the model ignored the image, and the benchmark was not what it seemed

**Challenge.** On VQA-RAD the model was stuck at about 44 %, while papers report 77–80 %. Already in my early versions,
many wrong yes/no answers had 96–99 % confidence, and the heat maps sat on the "R" side markers of X-rays instead of
on anatomy.

**Finding the cause.** I wrote a wrong-image test: answer every test question again with an unrelated image in
place of the real one. On VQA-RAD, yes/no accuracy did not move at all (65.74 % → 65.74 %), while SLAKE dropped 27
points. The model answered VQA-RAD from the wording alone. To find out why, I audited the data:

- 202 of the 203 VQA-RAD test images are also training images. Memorising images could not help, so the model learned
  question priors instead.
- The published numbers turned out to use a different training split. I downloaded VQA-RAD's official release
  (`load_vqarad_official`, v7 cell 4b). The 3,064 training questions papers use are the 1,797 free-form questions
  plus 1,267 templated "question frames", and those frames include near-copies ("twins", `twin_mask`) of about
  two thirds of the test questions (293 of 451).
- For a model that picks from known answers, the best possible score on open questions is 39 % without the frames and
  77 % with them. That one fact explains most of the gap.

**Fix.** I report both protocols:
- the clean split, which I kept as the honest number: 45 %;
- the papers' split, for comparison with the literature.

For the papers' split, Stage R (v7) fine-tunes on VQA-RAD with the frames and with my Twin Agreement loss
(`twin_agreement`). v7 reached only 50 %; the model was too constrained (half frozen, a low learning rate, mixed with
SLAKE) to learn the twins. v7.1 trains on VQA-RAD alone, unfreezes everything, and chooses the epoch on a validation
set that contains twins like the test set. It reaches **70.1 %**. A breakdown by twin and no-twin questions shows the
gain is entirely on test questions that have a twin. Questions without one are unchanged, which I state openly rather
than claim a better model.

The wrong-image test became a feature of the app: image reliance (`Engine.reliance`) runs it for a single question.

### Colab ran out of memory before training started

**Challenge.** The v3 notebook crashed the T4 runtime ("session crashed after using all available RAM") while caching
the images, before the first training step.

**Cause.** The cache collected every preprocessed image in a Python list and then called `np.stack`. For a moment it
held two full copies, about 8 GB at peak, on a machine with 12.7 GB of RAM that also holds the datasets and PyTorch.

**Fix.** `ImageStore` (cell 2) de-duplicates images by content hash and appends each preprocessed image, as raw
`uint8` bytes, to one file on disk, so the collection is never in RAM. `open_images` (cell 3) reads that file back with
`np.memmap`. The operating system pages in only the images a batch needs, so the 3–4 GB of images never have to fit
in memory. With per-epoch resume files kept on local disk, a session that dies mid-run continues where it stopped.

## Looking back

**What I would do differently:**

- **Audit the data before designing the model.** A near-duplicate check across splits, and a look at how each
  benchmark's published numbers are produced, would have saved two model versions (v4 and v5) aimed at a VQA-RAD
  problem that was really a data problem.
- **Design the bundle format and the app first.** I would decide what the app needs (`bundle.json`, an export cell)
  before training v3, instead of retrofitting each notebook's export, and test the app with the real checkpoints
  sooner.
- **Keep the network in one shared Python module** that both the notebooks and the app import, instead of two copies.

**What I would add with more time:**

- **Better open answers for pathology.** Many of
  PathVQA's open answers are fragments of figure captions that no picker can match. Retrieving similar training
  captions, or training a generative decoder on far more pathology text, might help.
- **Calibrated confidence.** The model is sometimes 95 % sure and wrong. Temperature scaling on validation would make
  the confidence ring more honest.
- **Automatic choice of the predictor** for uploads, and a warning when an image looks unlike every training image
  (out of distribution).
- **A version that runs entirely in the browser** so nobody has to install anything.
- **Patient-level splits and a small study with clinicians**, to find out which questions they would actually ask.

## AI Assistance

I asked Claude to help me learn how to write launch scripts for Windows, macOS, and Unix shells. It provided explanations and code examples, which I learned to integrate into my app, and helped me with debugging problems related to it. I also asked Claude for help writing detailed documentation in the training notebooks and improving the interface. I adapted its suggestions to fit my design, but the decisions about which features and elements to include were mine. I wrote the model training scripts entirely myself, using architectures from classic backbones.