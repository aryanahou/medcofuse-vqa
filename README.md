# MedCoFuse VQA

**Ask questions about a radiology or pathology image**

By Aryana Hou · CS50 final project

Medical Co-attention Fusion (MedCoFuse) is a medical visual question answering (VQA) system. You give it a medical image (a CT or MRI slice, a chest X-ray, a microscope slide, or a photo of a pathology specimen) and a question in
plain English, either yes/no ("Is the lung healthy?") or open ("What diseases are included in the picture?"). It
answers and shows how sure it is and which other answers it considered. Two heat maps (attention and Grad-CAM) show
which parts of the image the answer came from. 

I designed and trained the model in Google Colab notebooks (included in `notebooks/`), on a free T4 GPU. It is
built only from standard ImageNet image backbones (ConvNeXt-S and EfficientNetV2-S) and a BERT question encoder,
plus my own fusion architecture, training losses and medical pretraining stage. It uses no pretrained medical
foundation model. It is trained and tested on three public benchmarks: **SLAKE** (CT, MRI, chest X-ray), **VQA-RAD**
(radiology questions written by clinicians) and **PathVQA** (pathology). The app is a prototype for students and those who are curious about medical VQA models, **not a medical device**.

Test-set accuracy of the model inside the app:

| Benchmark | Test questions | Accuracy | Yes/no | Open |
|---|---|---|---|---|
| SLAKE (English) | 1,061 | 82.6 % | 88.7 % | 79.8 % |
| VQA-RAD (the split papers use) | 451 | 70.1 % | 81.3 % | 56.0 % |
| PathVQA | 6,111 | 62.9 % | 88.7 % | 31.4 % |

## Video

**Video:** <PASTE YOUR VIDEO URL HERE>

## What is in this folder

| Path | What it is |
|---|---|
| `README.md` | This manual. |
| `DESIGN.md` | How and why the app is built this way. |
| `MedCoFuse-VQA/` | The app itself |
| `MedCoFuse-VQA/Start on Windows.bat`, `Start on Mac.command`, `start.sh`, `launch.py` | One-click launchers that install everything the app needs on their first use |
| `MedCoFuse-VQA/START HERE.txt` | A one-page version of these instructions for people who download the app. |
| `MedCoFuse-VQA/server.py` | The web server. |
| `MedCoFuse-VQA/medvqa/` | The inference engine (`engine.py`), the network (`model.py`), shared helpers (`common.py`), the model downloader (`hub.py`), and a fake engine for working on the interface (`mock.py`). |
| `MedCoFuse-VQA/static/` | The web page: `index.html`, `app.css`, `app.js`. |
| `MedCoFuse-VQA/models/v7_1/` | The trained model: the answer list, the tokenizer, the sample cases and, once you add them (Setup, step 2), the weights in `weights/*.safetensors` (2 GB, not in the GitHub repository). |
| `MedCoFuse-VQA/tools/` | The scripts that build, check, and package the model bundle: `build_bundle.py`, `find_demo_cases.py`, `make_portable.py`, `package_app.py`, `publish.py`, and the tests `selftest.py`, `test_hub.py`, `test_v7.py`. |
| `notebooks/` | The Colab notebooks that I used to build and train the various models that I went through (`MedCoFuse_VQA*.ipynb`, v1 to v7.1) and the one that builds this app (`MedCoFuse_App_v7_1.ipynb`). They are saved without outputs; the results are in this README and in `DESIGN.md`. |

## Requirements

- A 64-bit computer running Windows 10/11, macOS 12 or newer, or Linux.
- **Python 3.11, 3.12 or 3.13** if one is already installed. If none is, nothing needs to be installed by hand: the
  launcher downloads a private copy of Python 3.12 (about 50 MB) with [uv](https://github.com/astral-sh/uv).
- **Internet for the first start only.** The launcher installs the Python libraries the model needs into a private
  folder (about 1 GB): PyTorch (CPU build), torchvision, timm 1.0.31, transformers 5.24.0, safetensors, pillow,
  numpy and pydicom. The timm and transformers versions are pinned to the ones the model was trained with.
- About 3 GB of free memory (RAM) and 4 GB of free disk space.
- A web browser (Chrome, Edge, Firefox or Safari).
- **The model weights** (five `.safetensors` files, 2.05 GB in total), which must end up in
  `MedCoFuse-VQA/models/v7_1/weights/`. They are too large for GitHub, so they are not in this repository: they are
  in this Google Drive folder:
  **https://drive.google.com/drive/folders/1gv06frHHvQ-p5VgfFru8JVB6Ie2pq8Ss?usp=sharing**.
  Setup, step 2, shows how to put them in place.

It was tested on Windows 11. The Mac and Linux launcher (`start.sh`) does the same steps. Retraining the model is
not needed to test the app; retraining needs Google Colab with a T4 GPU and Google Drive (see "Retraining the model" below).

## Setup

There is nothing to compile and no database. You need the code (step 1) and the model weights (step 2); the first
start (see Running) installs the Python libraries by itself.

### 1. Get the code

In a terminal (on Windows: PowerShell or Terminal), type

```
git clone https://github.com/aryanahou/medcofuse-vqa.git
cd medcofuse-vqa
```

Without Git: on https://github.com/aryanahou/medcofuse-vqa click **Code → Download ZIP**, unzip it, and open the
unzipped folder (`medcofuse-vqa-main`) in a terminal. All the commands below are typed from this folder, the one
that holds `README.md`.

### 2. Get the model weights (2.05 GB)

The five weight files must go into `MedCoFuse-VQA/models/v7_1/weights/`. This folder is not in the repository, so
the commands below create it. 

Open the Drive folder
(https://drive.google.com/drive/folders/1gv06frHHvQ-p5VgfFru8JVB6Ie2pq8Ss?usp=sharing) and click **Download all**.
Google Drive zips the files; this can take a minute and may produce two zip files. Choose *Download anyway* if Drive
warns that it can't scan large files for viruses. Unzip what you downloaded, create the folder
`MedCoFuse-VQA/models/v7_1/weights` if it doesn't exist, and move the five `.safetensors` files into it. Move the
files themselves into the folder.

**Check the result.** `MedCoFuse-VQA/models/v7_1/weights/` must contain exactly these five files, with these sizes
(`ls -l` on Mac/Linux, `dir` on Windows, or File Explorer's *Properties*):

| File | Size (bytes) |
|---|---|
| `convnext_small_bda11463_epoch10.safetensors` | 433,796,306 |
| `convnext_small_bda11463_epoch12.safetensors` | 433,796,306 |
| `rad_standard_convnext_small_cc83647f_epoch18.safetensors` | 434,042,194 |
| `rad_standard_tf_efficientnetv2_s_932b1137_epoch18.safetensors` | 374,196,338 |
| `tf_efficientnetv2_s_92eff31f_epoch11.safetensors` | 373,950,450 |

A file that is only a few KB is a Google error page rather than the weights (Drive limits how often a file can be
downloaded per day): delete it and try again.

### 3. Optional: your own virtual environment

Skip this if you start the app with the launchers (Running). If you'd rather manage the libraries yourself, from
this folder:

```
cd MedCoFuse-VQA
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install timm==1.0.31 transformers==5.24.0 safetensors pillow numpy pydicom
```

On Windows, type `py -3.12 -m venv .venv` and `.venv\Scripts\activate` for the second and third lines.

## Configuration

Optional settings:

| Setting | How | Effect |
|---|---|---|
| Port | `sh start.sh --port 8080`, or `python server.py --port 8080` | Default: 8000, or the next free port. |
| NVIDIA GPU | `sh start.sh --gpu` (on Windows, `"Start on Windows.bat" --gpu` in a terminal) | Installs the CUDA build of PyTorch (about 2.5 GB) and answers faster. |
| Library folder | environment variable `MEDVQA_HOME` | Where the launcher puts the private Python and libraries. Defaults: `%LOCALAPPDATA%\MedCoFuseVQA` (Windows), `~/Library/Application Support/MedCoFuseVQA` (Mac), `~/.local/share/medcofuse-vqa` (Linux). Delete that folder to uninstall. |

## Running

Open the `MedCoFuse-VQA` folder, then:

- **Windows:** Double-click **Start on Windows.bat**. If nothing happens or Windows blocks it (Smart App Control), right-click an empty spot in the folder, choose Open in Terminal, and type py launch.py. Or, install Git for Windows and run the Shell script instead. 
- **Mac:** double-click **`Start on Mac.command`**. If macOS says it can't be opened, right-click it, choose *Open*,
  then *Open*.
- **Linux or cs50.dev:** in a terminal, from this folder, type

  ```
  cd MedCoFuse-VQA
  sh start.sh
  ```

A terminal window should open. The first start prints `--- installing ... ---` lines while it
installs the libraries (5–15 minutes). Every start then prints

```
Starting MedCoFuse-VQA. The browser opens by itself once the server runs (the model takes up to a minute to load).
```

followed by a line like `MedCoFuse-VQA 1.0.0 | models: ... | loading 'v7_1' | open http://127.0.0.1:8000/`. Your
browser opens that address, or you may need to open it yourself. The page has three columns: sample cases on
the left, a dark image viewer in the middle, and the question panel on the right. The badge in the top right says
*Loading model* for up to a minute, then turns green: **Ready · CPU**. 

Keep the terminal window open while you use the app. To stop it, close the window or press Ctrl+C.

If you set up a virtual environment by hand (Setup), start the app with `python server.py --open` from the
`MedCoFuse-VQA` folder instead. `python server.py --mock` starts the interface alone, with made-up answers and no
PyTorch or model needed.

## Using

1. **Open a sample case.** In the left column, click on any of the demo cases. The image appears in the
   viewer, and the *Image type* switches to the type it belongs to. Cases marked unseen are test images with no copy in the training data. Cases labelled in amber, such as *PathVQA case 4*, are test images that also
   appear in the training set.
2. **Ask a verified question.** Under the question box, click any of the suggested questions that came from the benchmark's test set; the grey pill on the right is the reference answer.
   After a few seconds the answer panel shows its answer with a confidence ring. The answer card has a green edge
   when the answer matches the reference and a red one when it doesn't.
3. **Read how the answer was formed.** Below the answer:
   - *Yes or no* / *Most likely answers*: the probabilities of the alternatives.
   - *How the answer was formed*: each of the two networks' own answer, confidence and ensemble weight; whether the
     question was read as yes/no or open; and how much the answer used fine versus coarse image detail.
   - **Image reliance**: the same question asked about four unrelated images. If the model has a higher confidence for this image rather than the other random ones, it means the answer really depended on the image, which is the result we want.
4. **Look at the heat maps.** In the viewer's toolbar, switch between *Image*, *Attention* (where the model read the
   answer from) and *Grad-CAM* (regions whose features raised this answer). *Map of* shows one network or the
   ensemble, *Opacity* fades the map, and *Network input* shows the square, padded picture the network actually sees.
5. **Upload your own image.** Click *Upload an image*, or drop a file on the viewer. PNG, JPEG, TIFF, BMP, WebP and
   DICOM work. The app picks *Pathology* for colour images and *Radiology* for greyscale ones, and says so under the
   *Image type* buttons; for radiology, choose SLAKE or VQA-RAD yourself. Each button answers with a different
   checkpoint, the one trained on that benchmark. Then type a question and press Enter, or click a suggestion.
   Questions phrased like the benchmarks' work best:
   - Radiology: "What modality is used to take this image?", "Which part of the body does this image belong to?",
     "What diseases are included in the picture?", "Is this image normal?", "Where is the abnormality?"
   - Pathology: "Where is this from?", "Is carcinoma present?", "Does this image show necrosis?"
6. **Other features.** *Earlier questions on this image* lists every answer for the current image; click one to show it
   and its heat maps again. *About* (top right) shows the model, its ensembles and its test accuracy. 

## Checking that it works

With the libraries installed (by the launcher's first start, or by hand as in Setup), from the `MedCoFuse-VQA`
folder:

```
python tools/selftest.py
```

(If you used the launcher, its Python is inside the library folder listed under Configuration, for example
`%LOCALAPPDATA%\MedCoFuseVQA\env-py312\Scripts\python.exe tools\selftest.py` on Windows.) It builds a small fake
model with random weights and checks the whole path: loading, the ensemble decision, both heat maps, image reliance,
every HTTP endpoint, the `.safetensors` conversion and the model download code. It ends with
`all checks passed in N s`. `python tools/test_hub.py` runs the download tests alone and needs only
the standard library.

## Retraining the model (optional)

Everything above uses the finished model. To rebuild it, open the notebooks in Google Colab
(*Runtime → Change runtime type → T4 GPU*) and run each one top to bottom. Each saves its finished runs to Google
Drive and reuses them, so an interrupted session continues where it stopped.

1. `notebooks/MedCoFuse_VQA_v3.ipynb`: the main model. Stage 0 pretrains each backbone on ROCOv2 radiology
   image–caption pairs; then the classifier trains on all three benchmarks. Outputs go to `MyDrive/medvqa_v3`. 
2. `notebooks/MedCoFuse_VQA_v6.ipynb`: answer writers on top of the frozen v3 models (`MyDrive/medvqa_v6`).
3. `notebooks/MedCoFuse_VQA_v7.ipynb`, then `notebooks/MedCoFuse_VQA_v7_1.ipynb`: Stage R, the VQA-RAD fine-tune on
   its official release (`MyDrive/medvqa_v7`). Cell 20 writes `export/`.
4. `notebooks/MedCoFuse_App_v7_1.ipynb`: builds this app's model bundle from `MyDrive/medvqa_v7`, checks it against
   the notebook's own test predictions, finds the demo cases and writes `MyDrive/MedCoFuse-VQA_v7_1_app.zip`.

v1 and v2 (early versions built on a medical foundation model) and v4 and v5 (experiments that did not
beat v3) are included for completeness. `DESIGN.md` explains how the versions relate.

## Troubleshooting

- **"Could not install PyTorch", or the first start stops.** Check the internet connection and start again. To start
  the installation over, delete the library folder listed under Configuration.
- **The browser did not open.** Open the address printed in the terminal (for example `http://127.0.0.1:8000/`).
- **"No model bundle found", or an error about a missing `.safetensors` file.** The weights are missing or in the wrong
  place: follow Setup, step 2, and check that the five files are directly inside `MedCoFuse-VQA/models/v7_1/weights/`
  with the listed sizes.
- **The first answer about an image takes a few seconds.** It runs both image networks once; later questions about
  the same image reuse their output and are fast.
- **"The server is busy".** More than eight questions were waiting. Try again in a moment.

## Credits

- Data: SLAKE ([BoKelvin/SLAKE](https://huggingface.co/datasets/BoKelvin/SLAKE)), VQA-RAD
  ([flaviagiammarino/vqa-rad](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) and the official release on
  OSF), PathVQA ([flaviagiammarino/path-vqa](https://huggingface.co/datasets/flaviagiammarino/path-vqa)) and ROCOv2
  ([eltorio/ROCOv2-radiology](https://huggingface.co/datasets/eltorio/ROCOv2-radiology)). The sample images come from
  these datasets' test splits.
- ImageNet-pretrained backbones from [timm](https://github.com/huggingface/pytorch-image-models)
  (`convnext_small.fb_in22k_ft_in1k_384`, `tf_efficientnetv2_s.in21k_ft_in1k`), `bert-base-uncased` from
  [Hugging Face transformers](https://github.com/huggingface/transformers), and [PyTorch](https://pytorch.org).

Not a medical device. Do not use it for diagnosis or treatment decisions.
