# Demo script: MedCoFuse-VQA v7.1

Every question below was answered correctly by the web app's own code when this bundle was built, from the saved
image file, in float16 (GPU) and float32 (CPU precision). Confidence is the app's; *image reliance* compares the
answer's probability with this image against unrelated images of the same domain (large = the image mattered).

Open a case directly with `http://<server>/?case=<case id>&q=<question number>`.

## SLAKE case 1  (`slake-1`, file `samples/slake-1.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | which is bigger in this image, kidney or spleen? | spleen | spleen | 95% | 95% vs 7% on other images |
| 2 | which is the kidney? | symmetrical to the bone marrow | symmetrical to the bone marrow | 89% | 89% vs 9% on other images |
| 3 | which part of the body does this image belong to? | abdomen | abdomen | 97% | 97% vs 24% on other images |
| 4 | what diseases are included in the picture? | liver cancer | liver cancer | 94% | 94% vs 25% on other images |

## SLAKE case 2  (`slake-2`, file `samples/slake-2.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | what organ system is pictured? | chest | chest | 97% | 97% vs 24% on other images |
| 2 | how much damage will be caused to the body taking such an image? | a little | a little | 97% | 97% vs 24% on other images |
| 3 | is this a coronal plane? | yes | yes | 98% | 98% vs 37% on other images |
| 4 | what color is the lung in the picture? | black | black | 97% | 97% vs 64% on other images |

## SLAKE case 3  (`slake-3`, file `samples/slake-3.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | what is the largest organ in the picture? | brain | brain | 97% | 97% vs 0% on other images |
| 2 | where is the tooth in this image? | top | top | 89% | 89% vs 31% on other images |
| 3 | what modality is shown in this image? | ct | ct | 97% | 97% vs 48% on other images |
| 4 | in what plane is this image scanned? | transverse plane | transverse plane | 97% | 97% vs 49% on other images |

## SLAKE case 4  (`slake-4`, file `samples/slake-4.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | how many kidneys in this image? | 0 | 0 | 97% | 97% vs 8% on other images |
| 2 | which part of the body does this image belong to? | abdomen | abdomen | 98% | 98% vs 24% on other images |
| 3 | what diseases are included in the picture? | liver cancer | liver cancer | 96% | 96% vs 25% on other images |
| 4 | where is/are the abnormality located? | liver | liver | 85% | 85% vs 22% on other images |

## SLAKE case 5  (`slake-5`, file `samples/slake-5.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | how much damage will be caused to the body taking such an image? | a little | a little | 97% | 97% vs 24% on other images |
| 2 | is this a transverse plane? | no | no | 98% | 98% vs 27% on other images |
| 3 | which organs/organ in the picture belong to the circulatory system? | heart | heart | 97% | 97% vs 49% on other images |
| 4 | is the lung abnormal? | yes | yes | 98% | 98% vs 51% on other images |

## SLAKE case 6  (`slake-6`, file `samples/slake-6.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | what diseases are included in the picture? | brain edema, brain enhancing tumor, brain non-enhancing tumor | brain edema, brain enhancing tumor, brain non-enhancing tumor | 91% | 91% vs 13% on other images |
| 2 | which organ system is imaged? | head | head | 97% | 97% vs 24% on other images |
| 3 | is this a ct scan? | no | no | 98% | 98% vs 27% on other images |
| 4 | what kind of symptoms will the disease on the left lobe of brain in the picture bring to the patient? | visual impairment, vomiting, tinnitus, increased intracranial pressure | visual impairment, vomiting, tinnitus, increased intracranial pressure | 90% | 90% vs 27% on other images |

## VQA-RAD case 1  (`vqarad-1`, file `samples/vqarad-1.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | what imaging modality was used to take this image? | xray | x-ray | 96% | 96% vs 15% on other images |
| 2 | where is the abnormal mass located with respect to the lungs? | right upper lobe | right upper lobe | 81% | 81% vs 7% on other images |
| 3 | how large is the mass in the right upper quadrant? | 3.4 cm | 3.4 cm | 87% | 87% vs 19% on other images |
| 4 | size of the mass in the right upper quadrant? | 3.4 cm | 3.4 cm | 96% | 96% vs 31% on other images |

## VQA-RAD case 2  (`vqarad-2`, file `samples/vqarad-2.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | which sign do you see in the aortopulmonary window in this image? | middle mogul | middle mogul | 97% | 97% vs 21% on other images |
| 2 | what characteristic finding do you see in the aortopulmonary window? | middle mogul | middle mogul | 98% | 98% vs 28% on other images |
| 3 | how would you describe the aortopulmonary window? | middle mogul | middle mogul | 98% | 98% vs 33% on other images |

## VQA-RAD case 3  (`vqarad-3`, file `samples/vqarad-3.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | what side of the brain is a lesion on? | left | left | 91% | 91% vs 5% on other images |
| 2 | is the lesion on the left or right side of the brain? | left | left | 93% | 93% vs 8% on other images |
| 3 | is the lesion wedge-shaped? | yes | yes | 96% | 96% vs 30% on other images |
| 4 | is this consistent with an acute infarction? | yes | yes | 96% | 96% vs 55% on other images |

## VQA-RAD case 4  (`vqarad-4`, file `samples/vqarad-4.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | what abnormality is present? | bleeding in the right posteroinferior cerebellum | bleeding in the right posteroinferior cerebellum | 98% | 98% vs 0% on other images |
| 2 | where is the abnormality? | right posteroinferior cerebellum | right posteroinferior cerebellum | 98% | 98% vs 0% on other images |
| 3 | is this a ct of the abdomen? | no | no | 91% | 91% vs 51% on other images |

## PathVQA case 1  (`pathvqa-1`, file `samples/pathvqa-1.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | where is this? | lung | lung | 93% | 93% vs 48% on other images |
| 2 | what is present? | respiratory | respiratory | 87% | 87% vs 46% on other images |
| 3 | how many antitrypsin does this image show lung, emphysema and bronchial hemorrhage, alpha-deficiency? | 1 | 1 | 87% | 87% vs 88% on other images |

## PathVQA case 2  (`pathvqa-2`, file `samples/pathvqa-2.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | what does this image show? | heart | heart | 95% | 95% vs 24% on other images |
| 2 | what is present? | cardiovascular | cardiovascular | 93% | 93% vs 24% on other images |
| 3 | where is this from? | heart | heart | 97% | 97% vs 32% on other images |
| 4 | is cardiovascular present? | yes | yes | 98% | 98% vs 81% on other images |

## PathVQA case 3  (`pathvqa-3`, file `samples/pathvqa-3.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | what does this image show? | heart | heart | 93% | 93% vs 24% on other images |
| 2 | what is present? | cardiovascular | cardiovascular | 91% | 91% vs 24% on other images |
| 3 | where is this from? | heart | heart | 96% | 96% vs 33% on other images |
| 4 | is cardiovascular present? | yes | yes | 99% | 99% vs 81% on other images |

## PathVQA case 4  (`pathvqa-4`, file `samples/pathvqa-4.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | what does this image show? | lung | lung | 90% | 90% vs 18% on other images |
| 2 | what is present? | respiratory | respiratory | 95% | 95% vs 44% on other images |
| 3 | where is this? | lung | lung | 97% | 97% vs 47% on other images |

## PathVQA case 5  (`pathvqa-5`, file `samples/pathvqa-5.jpg`)

| # | Question | Expected answer | App answer | Confidence | Image reliance |
|---|---|---|---|---|---|
| 1 | what is present? | respiratory | respiratory | 88% | 88% vs 46% on other images |
| 2 | where is this? | lung | lung | 87% | 87% vs 49% on other images |
| 3 | how many antitrypsin was talc used to sclerose emphysematous lung, alpha-deficiency? | 1 | 1 | 96% | 96% vs 85% on other images |

## Accuracy of this bundle on the full test splits (app code)

| Dataset | n | Overall | Yes/no | Open | Notebook overall | Per-question agreement |
|---|---|---|---|---|---|---|
| slake | 1061 | 82.56 | 88.73 | 79.84 | 83.60 | 91.3% of 310 |
| vqarad | 451 | 70.07 | 81.28 | 56.00 | 70.07 | 99.8% of 425 |
| pathvqa | 6111 | 62.94 | 88.72 | 31.44 | 63.59 | 73.5% of 3138 |
