# Listing assistant for an online marketplace

A seller uploads a product photo. The system suggests the category and completes the title.

**Problem.** Sellers choose categories and type titles by hand. This is slow, and a product in the wrong
category is hard to find.

**Result so far.** The image model fills in the category for 90 % of new product photos, and 99.0 % of
these categories agree with the seller label. It sends the other photos to the seller for a manual choice.
The autocomplete can save up to 64 % of the key presses for a title.

| Part | Status |
|---|---|
| 1. Image classifier: photo → category | Done |
| 2. Title autocomplete: first words → next word | Done |
| 3. REST API in a container | Done |
| 4. Pipeline with data and model versions | Done |
| 5. A/B test and monitoring dashboard (simulated traffic) | Planned |

## 1. Image classifier

### Data

The source is [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html):
147,702 real product listings with photos. I use 29 categories.

![One photo for each category](reports/figures/image_categories.png)

**Figure 1.** One train photo for each of the 29 categories. Most photos have a white background, but rugs
and some furniture appear in a room. Photos from a phone camera are not in the data.

The raw data has problems that would make the results wrong. Table 1 shows each problem and the solution.

**Table 1.** Data problems. The last two rows matter most: without them, the test would be too easy.

| Problem | Solution |
|---|---|
| Seller labels overlap: some boots have the label `BOOT`, others `SHOES` | Merge the labels into one category |
| Labels such as `HOME` are too vague to see in a photo | Do not use them |
| Many `HAT` listings are face masks | Remove them by title |
| Some "sofas" are fabric samples. Automatic translation hides this: "swatch" became "Reloj" (a watch) | Remove photos that show one flat colour |
| 44 % of the listings are phone cases | Limit the photos per category and measure macro-F1, which gives each category the same weight |
| Different listings share the same photos | Put all linked listings into one family, and keep each family in one split |
| Different families contain almost the same photo, for example one product in two colours | Remove the 2,065 train photos that are too similar to a validation or test photo |

The final set has 8,247 train, 4,272 validation and 4,283 test photos. Validation and test contain one photo
per product family.

### Models

**Table 2.** Test results. The fine-tuned network is the best model. The 95 % interval of its gain over frozen
features is 0.016 to 0.041 macro-F1, so the gain is not a random effect of the test sample.

| Model | Macro-F1 (95 % interval) | Accuracy | Correct category in top 3 |
|---|---|---|---|
| 12 × 12 pixel thumbnail + logistic regression | 0.485 (0.468–0.502) | 64.1 % | 80.5 % |
| Frozen MobileNetV3 features + logistic regression | 0.881 (0.864–0.896) | 94.4 % | 98.6 % |
| **Fine-tuned MobileNetV3** | **0.910 (0.894–0.922)** | **96.0 %** | **98.7 %** |

I chose MobileNetV3-Large because it is small (17 MB). It trains in about 20 minutes on a GTX 1050 with 2 GB of
memory, and a small network is a good fit for a server without a GPU.

![F1 for each category](reports/figures/image_f1_by_category.png)

**Figure 2.** F1 for each category, from best to worst. The line between the points shows the gain from
fine-tuning. The gain is largest for cabinets, tables, shelves, lamps and planters. For a few small categories, such
as light bulbs, the frozen features are slightly better. `cabinet_dresser` and `supplement` stay weak: cabinets look
like shelves and tables, and the source labels similar bottles as food or as supplement. Categories with fewer than
50 test photos have uncertain values.

### When does the system decide alone?

The system fills in a category only when the model confidence is above a limit. I choose the limit without the
test photos, with two rules:

1. At least 97 % of the automatic categories are correct.
2. At least 90 % of products of unknown types (for example, tools) are rejected.

**Table 3.** Effect of the limit. Accuracy alone is not a sufficient rule: it accepts 46 % of unknown products.
I added the second rule after the first evaluation showed this problem. "Unknown products" are 627 photos of five
product types that were not used for training or for the choice of the limit.

| Rule | Limit | Automatic | Correct | Unknown products rejected |
|---|---|---|---|---|
| Accuracy only | 0.358 | 98.4 % | 97.0 % | 54.4 % |
| **Accuracy and unknown products** | **0.737** | **89.7 %** | **99.0 %** | **91.4 %** |

![Accuracy against the share of automatic categories](reports/figures/image_coverage.png)

**Figure 3.** Each point of the line is one possible limit. A strict limit is on the left: few automatic
categories, almost all correct. The orange point is the chosen limit. To the right of it, the accuracy falls
quickly.

### Errors

![Most confident errors](reports/figures/image_errors.png)

**Figure 4.** The 16 most confident errors on the test photos. The first line above each photo is the seller label,
and the line with the arrow is the answer of the model. In at least 9 photos the seller label is wrong and the model
is right: for example, batteries with the label `food` and earrings with the label `ring`. The model can therefore
also help to find wrong labels in a catalogue. Most of the other errors are food against supplement.

### Limits

- The photos come from a professional catalogue. The accuracy on phone photos will be lower, and I did not
  measure it.
- The labels contain errors (Figure 4), so the scores are approximate.
- Some fabric samples with a pattern remain in the furniture categories.
- Most products are Amazon's own brands. Other sellers can have different products.

## 2. Title autocomplete

While the seller types, the system shows three words that can come next. The model also gets the category from
the photo, so the same start of a title gives different suggestions (Table 4).

**Table 4.** Best three suggestions of the Transformer for the same text in different categories. Compare the rows
with the same text: only the category changes.

| Category from the photo | Seller typed | Suggestions |
|---|---|---|
| handbag | Women's Leather | Tote, Sling, Crossbody |
| footwear | Women's Leather | Slip, Ballet, Casual |
| table_desk | Modern Round | End, Coffee, Nightstand |
| unknown | Modern Round | Capped, Hanging, Family |

### Data

I use the English titles of the same dataset: 19,078 for training, 5,978 for validation and 6,181 for the test.
Three steps keep the test realistic:

- I remove template text such as "Amazon Brand -". No seller types it, and it is very easy to predict.
- Each product family stays in the same split as in the image part.
- I remove train titles that differ from a validation or test title only in numbers or punctuation.

### Models and results

I simulate a seller who types the test titles. The seller accepts the right word with one key as soon as it is on
the screen. The measure is the share of key presses saved. A title needs 70 key presses on average without help.
The highest possible value is 78 %, because each word needs at least one key press.

**Table 5.** Key presses saved on the test titles. "New titles" are the 24 % of test titles that share less than half
of their words with any train title. The Transformer is better than the n-gram model, and the difference is larger
for new titles. The 95 % interval of each value is about ±0.4 percentage points.

| Model | All titles | New titles | Right word shown before the first letter |
|---|---|---|---|
| Most frequent words | 43.1 % | 39.6 % | 14.7 % |
| N-gram (counts of up to 6 words) | 62.6 % | 51.6 % | 63.7 % |
| Transformer without category | 62.9 % | 53.5 % | 63.1 % |
| **Transformer** | **63.9 %** | **54.3 %** | **66.0 %** |
| Transformer and n-gram together | 64.7 % | 54.5 % | 68.9 % |

- **A simple model is almost as good.** The n-gram model is only 1.3 points behind the Transformer. Catalogue
  titles follow fixed patterns, and 19,000 titles are few for a neural network.
- **The category helps** by 1.0 point.
- **The API uses the Transformer alone.** The combination is 0.8 points better, but it needs a second
  model in memory. The Transformer has 3.8 million parameters and needs about 3 ms for one suggestion on a CPU.

![Key presses saved for each category](reports/figures/text_saved_by_category.png)

**Figure 5.** Key presses saved for each category, from best to worst. The line shows the gain of the Transformer over
the n-gram model. Phone cases have fixed title patterns, so both models are equally good there. Categories with
fewer than 50 titles have uncertain values.

### Limits

- The simulated seller always sees and accepts the right word. Real sellers save less.
- A word that is not in the vocabulary of 5,298 words gets no suggestion.
- The test uses the category from the source data. In the product, the photo model gives it and is sometimes wrong
  or not sure.
- 76 % of the test titles are similar to a train title, because most products are Amazon's own brands. For other
  sellers, the value for new titles is the better estimate.

## 3. REST API

The website of the marketplace needs two answers, so the API has two functions.

| Request | Input | Answer |
|---|---|---|
| `POST /category` | Photo (up to 10 MB) | Category, and the best three candidates with their confidence |
| `POST /title` | Typed text and category | Up to three words that complete the text or come next |

If the confidence is below the limit from Table 3, `category` is empty and the seller chooses from the candidates.
Damaged images, files that are too large and unknown categories get a clear error. The API corrects the rotation of
phone photos and puts transparent images on a white background, because the model learned from such photos.

```bash
docker build -t listing-assistant .          # needs the trained models in models/
docker run --rm -p 8000:8000 listing-assistant

curl -F photo=@photo.jpg localhost:8000/category
curl -H 'content-type: application/json' \
  -d '{"text": "Modern Round ", "category": "table_desk"}' localhost:8000/title
# {"words":["End","Coffee","Nightstand"]}
```

The page `localhost:8000/docs` lets you try both functions in the browser.

**Table 6.** Median response times of the container on a laptop processor (8 threads, no GPU) with 400 test photos.
Each cell shows two measurements: on a cool computer, and on a warm computer with other programs open. A warm
processor reduces its speed, so the second value is higher. A photo needs four times longer when four sellers send
one at the same time, because all photos share one processor. More traffic needs more containers.

| Request | 1 client | 4 clients | Requests per second |
|---|---|---|---|
| Photo | 22 ms / 37 ms | 95 ms / 161 ms | 45 / 24 |
| Title | 5 ms / 8 ms | 18 ms / 26 ms | 212 / 124 |

The container uses about 450 MB of memory. It gives the same category as the offline evaluation for all 400 photos.

**Decision.** The server uses CPU packages and training uses GPU packages. One lock file holds both sets, so the
versions are fixed. The GPU packages alone would add several gigabytes to the image.

## 4. Pipeline and versions

A company must be able to repeat the training, to update the models and to go back to an older version. Four tools do
this, and each tool has one task.

**Table 7.** Tools of the pipeline.

| Tool | Task |
|---|---|
| [DVC](https://dvc.org) | Knows the steps (Figure 6), runs only the steps that changed, and stores each version of the data files and models |
| [MLflow](https://mlflow.org) | Records the settings and the learning curve of each training |
| [Prefect](https://www.prefect.io) | Runs the retraining on a schedule and applies the quality gate |
| [GitHub Actions](.github/workflows/tests.yml) | For each push: checks the code, runs the tests, builds the container and sends a request to it |

```mermaid
flowchart LR
    download --> images --> features --> train_image --> evaluate_image
    features --> baselines --> evaluate_image
    images --> titles --> train_text --> evaluate_text
```

**Figure 6.** Steps of the pipeline. An arrow means "is an input for". If I change only the title model, DVC runs only
`train_text` and `evaluate_text`. All steps together need about one hour.

### Quality gate

The flow in [retrain.py](src/listing_assistant/retrain.py) runs the steps and compares the test results with the last
accepted version. If one value of Table 8 falls by more than the permitted loss, the flow restores the old models,
reports and data. It also does this when a step fails.

**Table 8.** Values of the quality gate, and the result when I repeated all steps. The first three columns show that
the results are reproducible. The permitted loss is two standard errors of the value on the test data, rounded up. A
smaller change can be chance.

| Value | First training | Repeated training | Permitted loss |
|---|---|---|---|
| Macro-F1 of the image model | 0.910 | 0.910 | 0.015 |
| Correct automatic categories | 99.1 % | 99.0 % | 0.5 points |
| Share of automatic categories | 89.4 % | 89.7 % | 1 point |
| Unknown products rejected | 93.0 % | 91.4 % | 2.5 points |
| Key presses saved | 63.9 % | 63.9 % | 0.5 points |

**Table 9.** Tests of the flow. After the second and the third test, the checksums of all models, data tables and
reports were the same as before.

| Test | Result |
|---|---|
| Nothing changed | No step runs, the version stays |
| A step fails on purpose | The flow restores the last version |
| Title model with 1 epoch instead of 20 | It saves only 54.3 % of the key presses. The flow rejects it and restores the last version |

### What the repetition showed

- **The first baseline was not stable.** The frozen features had a macro-F1 of 0.873 at first and 0.880 in the
  repetition, with the same data. Two settings were almost equally good, and rounding differences decided between them.
  A more exact solution removed this effect. The correct gain of fine-tuning is 2.9 points, not 3.7.
- **My first gate was too strict.** It permitted a loss of 1 point for each value and rejected the repeated model
  because of the unknown products. But this value uses only 627 photos, and two standard errors are 2 points. Now each
  value has its own limit.

### Limits

- The dataset does not change, so a scheduled run normally finds nothing to do. In a real marketplace, the download step
  would get the new listings.
- The gate compares with the last accepted version, so several small losses can add up.
- The stored versions are only on my computer. Another person must run all steps to get the models.

## Run it

You need Linux, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU and about 15 GB of disk space.

```bash
uv sync --extra gpu
uv run dvc repro                                   # download the data (3 GB) and run all steps
uv run pytest

uv run uvicorn listing_assistant.api:app           # API without Docker
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db    # training records on localhost:5000
```

Retraining with the quality gate, once or each Monday:

```bash
uv run python -m listing_assistant.retrain

uv run prefect server start                        # in a second terminal, page on localhost:4200
PREFECT_API_URL=http://127.0.0.1:4200/api uv run python -m listing_assistant.retrain --serve
```

If the computer stops during a retraining, go back to the last version with
`git restore dvc.lock reports && uv run dvc checkout --force`.

## Data credit

Amazon Berkeley Objects (c) Amazon.com, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dataset by Matthieu Guillaumin, Thomas Dideriksen,
Kenan Deng, Himanshu Arora, Jasmine Collins and Jitendra Malik. The figures show photos from this dataset, resized
and padded.
