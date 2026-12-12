# Ground to Orbit

**Can a network that learned to see from everyday photos read the Earth from space?**

MobileNetV2 was trained on ImageNet: dogs, cars and coffee mugs, photographed from the ground. This project reuses it
to classify **land use in Sentinel-2 satellite images** (forest, farmland, rivers, cities…) with transfer learning, turns
the classifier into a **land-use mapping tool**, and measures what the ImageNet pre-training is actually worth: against
the same network trained from scratch, with less and less labelled data, and with more or fewer layers fine-tuned.

[![Open the Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ground-to-orbit.streamlit.app)

## What's in the app

1. **Classify a tile.** Pick one of the test tiles (640 m × 640 m of Europe), browse the tiles the model gets wrong, or
   upload your own satellite view. You see the fine-tuned network's answer and a map of the evidence for any class.
   You also see how the frozen and from-scratch models compare, and what the *original* ImageNet classifier thinks the
   tile is (spoiler: kitchen utensils and fabrics). A robustness check re-classifies 8 randomly flipped and rotated
   versions, the same augmentations used in training.
2. **Map a region.** Slide the classifier over a 12.8 km × 12.8 km Sentinel-2 scene (Koblenz, the port of Rotterdam,
   the Po valley, Lake Annecy) or your own image. You get an interactive land-use map:
   - hover a tile for its class, click a legend entry to highlight that class, click a tile to inspect it;
   - hide low-confidence tiles;
   - see the area of each land-use type, and download the tile predictions as CSV.
3. **Is ImageNet worth it?** Test accuracy of the three approaches, the assignment's learning-curve plot (with the start
   of fine-tuning marked), how accuracy depends on the number of labelled tiles per class, and how many layers should
   be unfrozen.
4. **Inside the network.** What ImageNet "sees" in each land-use class, the feature space before and after
   fine-tuning (with a nearest-neighbour score), and a clickable confusion matrix that shows example tiles for every
   kind of mistake.

The explanatory text under each chart is generated from the measured results, so it reports what happened in your
training run.

## Get it running

The trained weights are in `models/`, so the app runs straight after cloning:

```bash
git clone https://github.com/hassanayoub409/ground-to-orbit.git
cd ground-to-orbit
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Requires Python 3.9 to 3.12 (TensorFlow 2.16.2 has no 3.13 build). TensorFlow 2.16.2 is pinned because it is the last
release with wheels for Intel Macs; weights are saved in a plain `.npz` format, so models trained with Colab's newer
TensorFlow load fine. On first start the app downloads the ImageNet MobileNetV2 weights (about 24 MB, cached by Keras).

**To retrain** (needs a GPU; Colab provides one for free), open `notebooks/train_on_colab.ipynb` in Colab, switch
the runtime to a T4 GPU and run the cells (about 75 minutes; `--quick` halves it). Copy the five files from the
downloaded `trained_models.zip` (`finetuned_weights.npz`, `frozen_head.npz`, `scratch_weights.npz`, `gallery.npz`,
`results.json`) into `models/`. The app's charts and explanations update automatically.

To deploy on Streamlit Community Cloud, choose Python 3.12 in the advanced settings.

## The method

The transfer-learning code follows the *Transfer Learning with MobileNetV2* assignment of the Deep Learning
Specialization (see Acknowledgements):

| Step | What happens | Setting |
|---|---|---|
| Data augmentation | `data_augmenter()`: random horizontal flip, random rotation | `RandomRotation(0.2)` |
| Stage 1: feature extraction | ImageNet MobileNetV2 without its top, **frozen**; new head: global average pooling → dropout → dense | 5 epochs, Adam, learning rate 0.001 |
| Stage 2: fine-tuning | unfreeze MobileNetV2 from layer 120 onwards | 5 more epochs, learning rate 0.0001 |

The only change for this problem is a 10-class output (softmax cross-entropy on logits) instead of the binary one.

`train.py` (run by the notebook) then runs the experiments the app shows:

- **From scratch:** the same MobileNetV2 with random weights, everything trainable, 15 epochs. Its batch norm runs in
  training mode with the Keras default momentum, so it can learn its statistics.
- **How many layers to unfreeze:** fine-tuning from layers 154 (nothing), 140, 120 (the assignment), 100, 70 and 0
  (everything). Every variant starts from the same stage-1 weights with the same budget, and the winner is picked on
  *validation* accuracy.
- **Data efficiency:** frozen, fine-tuned and from-scratch models trained on 10, 50 and 250 labelled tiles per class
  (2 seeds each, the same tiles for every approach), plus the full training set.
- **Analysis:** confusion matrices, the original ImageNet classifier's answers for every class, and 5-nearest-neighbour
  accuracy in feature space before and after fine-tuning.

Quick pipeline check without a GPU: `python train.py --fake-data --smoke --out /tmp/smoke` (a few minutes).
Run the tests with `pip install -r requirements-dev.txt && python -m pytest -q`.

## Results

One training run on a Colab T4 GPU, tested on 5,400 held-out tiles (`models/results.json`):

| Approach | Test accuracy | Trainable weights | Training time |
|---|---|---|---|
| Frozen ImageNet features + new head (stage 1) | 92.5% | 12,810 | 2.5 min |
| **Fine-tuned from layer 120 (stage 2, the assignment's recipe)** | **95.5%** | 1,620,874 | 5.5 min |
| Same MobileNetV2, trained from scratch | 90.4% | 2,236,682 | 23 min |

- **ImageNet pre-training is worth it, even from orbit.** Fine-tuning beats training from scratch by 5 points with a
  quarter of the training time. Without any fine-tuning, the frozen ImageNet features still beat the from-scratch
  network while training 0.6% of the weights.
- **It matters most when labels are scarce.** With 10 labelled tiles per class, frozen features reach 80% and
  fine-tuning 82% (mean of 2 seeds), while training from scratch reaches 16%, barely above chance (10%). From scratch
  still trails by about 30 points at 250 tiles per class. With 50 or 250 tiles per class, fine-tuning is no better
  than frozen features (about 1.5 points lower). Its advantage appears only with the full training set.
- **The assignment's unfreezing depth holds up.** Unfreezing 34 layers (`fine_tune_at = 120`) gave 95.5%. 54, 84 or
  all 154 layers gave 95.0 to 95.2%, and validation accuracy, which picks the winner, slightly prefers 54. Unfreezing
  only the top 14 layers (91.3%) did *worse* than keeping the base frozen for the same extra epochs (93.2%).
- **Fine-tuning reorganises the feature space.** A 5-nearest-neighbour classifier on the pooled features goes from
  83.4% (ImageNet features) to 94.2% (fine-tuned features).
- **ImageNet has no idea what it is looking at.** Before training, the original classifier calls most tiles
  "velvet" or "nematode". Industrial tiles get "muzzle", "cassette" and "space bar".

### Porting the assignment to Keras 3: two silent bugs

The assignment was written for TensorFlow 2.3. Run unchanged under Keras 3, its fine-tuning step **made the model
worse than not fine-tuning at all**. On a first full training run, test accuracy dropped from 92.5% (frozen) to 80.0%
(fine-tuned), and almost every forest tile was called herbaceous vegetation. Two Keras 3 behaviours caused it:

1. **Batch norm kept learning.** The assignment calls the base with `training=False` so that batch norm uses its
   ImageNet statistics. In Keras 3, an *unfrozen* `BatchNormalization` layer still switches to training mode inside
   `fit()`. Its statistics drifted towards each training batch while inference used something else, so validation
   accuracy swung between 70% and 86% as training accuracy climbed to 96%. The fix keeps batch-norm layers frozen
   when the layers around them are unfrozen. That is the assignment's stated intent ("avoid keeping track of
   statistics in the batch norm layer").
2. **Unfreezing worked only once.** `base_model.trainable = True` does not reach the inner layers when the flag is
   already `True`, so later calls left everything frozen. The fix sets each layer's flag explicitly.

A small check on CPU (150 training tiles per class, 1,000 test tiles, same stage-1 weights and budget): frozen
87.7%; fine-tuned the old way 71.5%; fine-tuned with batch norm kept frozen 89.8%. On the full training run, the
fixes took fine-tuning from 80.0% to 95.5%. Both bugs are covered by regression tests in `tests/test_project.py`.

A third, smaller one: `keras.backend.clear_session()` resets the global mixed-precision policy, so models built after
it silently trained in float32. `train.py` restores the policy after every reset.

## Data

- **EuroSAT (RGB):** 27,000 labelled 64 × 64 tiles from Sentinel-2, 10 m per pixel, 34 European countries, 10 classes
  (annual crop, forest, herbaceous vegetation, highway, industrial, pasture, permanent crop, residential, river,
  sea/lake). Split per class into 70% training, 10% validation and 20% test. Tiles are resized to 160 × 160, the input
  size used in the assignment. Downloaded automatically from Zenodo by `train.py`.
- **Example scenes** (`assets/scenes/`): 1280 × 1280-pixel windows of cloud-free summer Sentinel-2 Level-2A
  true-colour images, fetched from Microsoft Planetary Computer by `scripts/fetch_scenes.py`.

## Project structure

```
app.py                          # Streamlit app (5 tabs)
train.py                        # Trains all models, runs the experiments, writes models/
src/model.py                    # data_augmenter, landuse_model, unfreeze_top_layers (adapted from the assignment)
src/data.py                     # EuroSAT download, stratified split, tf.data pipeline
src/analysis.py                 # Features, class activation maps, PCA, k-NN score, portable weights
src/mapping.py                  # Cutting a large image into tiles, colour matching, areas
src/theme.py                    # Colours, land-use families, page styling
scripts/fetch_scenes.py         # Downloads the example Sentinel-2 scenes (needs rasterio)
notebooks/train_on_colab.ipynb  # One-click GPU training
assets/scenes/                  # Example scenes + scenes.json
models/                         # Put the five trained files here
tests/                          # pip install -r requirements-dev.txt && python -m pytest -q
```

## Limitations

- **10 classes only.** Greenhouses, airports, beaches, quarries or glaciers are forced into one of them, and the map
  shows that (see the greenhouses in the Rotterdam scene).
- **640 m tiles.** The map is coarse, and a tile with a road through a field gets one label.
- **Europe only.** Landscapes, crops and building styles elsewhere may look different.
- **Slightly different imagery.** EuroSAT was built from Sentinel-2 Level-1C data, the example scenes are Level-2A
  true-colour images, and uploads can be anything. The app's colour-matching switch removes the simplest part of that
  difference (per-channel brightness and contrast).
- **One run per setting.** Only the data-efficiency experiment uses several seeds. Differences of a few tenths of a
  percentage point are noise.

## Acknowledgements

- **Course.** The transfer-learning approach and the code of `data_augmenter`, `landuse_model` (originally
  `alpaca_model`) and the fine-tuning step in `src/model.py` are adapted from the *Transfer Learning with MobileNetV2*
  programming assignment of the **Convolutional Neural Networks** course, **Deep Learning Specialization** by
  **DeepLearning.AI** on **Coursera**. All rights to the original assignment materials are reserved by DeepLearning.AI
  and Coursera. The assignment's own dataset is **not** used or included. This project is not affiliated with or
  endorsed by DeepLearning.AI or Coursera.
- **EuroSAT:** P. Helber, B. Bischke, A. Dengel, D. Borth (2019), *EuroSAT: A Novel Dataset and Deep Learning Benchmark
  for Land Use and Land Cover Classification*, IEEE Journal of Selected Topics in Applied Earth Observations and Remote
  Sensing. MIT licence.
- **Sentinel-2 scenes:** contain modified Copernicus Sentinel data (2023, 2024), accessed through Microsoft Planetary
  Computer.
- **MobileNetV2:** M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen (2018), *MobileNetV2: Inverted Residuals and
  Linear Bottlenecks*. ImageNet weights from Keras Applications.
- **Class activation maps:** B. Zhou, A. Khosla, A. Lapedriza, A. Oliva, A. Torralba (2016), *Learning Deep Features for
  Discriminative Localization*.

## License

Code: MIT, see [LICENSE](LICENSE), except the parts adapted from the course assignment (marked in `src/model.py`),
whose rights remain with DeepLearning.AI.

**This project was vibe-coded with Claude. Any conceptual creativity remains that of author.**
