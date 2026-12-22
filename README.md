# Listing assistant for an online marketplace

A seller uploads a product photo. The system suggests the category and completes the title.

**Problem.** Sellers choose categories and type titles by hand. This is slow, and a product in the wrong
category is hard to find.

**Result so far.** The image model fills in the category for 89 % of new product photos, and 99.1 % of
these categories agree with the seller label. It sends the other photos to the seller for a manual choice.
The autocomplete can save up to 64 % of the key presses for a title.

| Part | Status |
|---|---|
| 1. Image classifier: photo → category | Done |
| 2. Title autocomplete: first words → next word | Done |
| 3. REST API in a container | Done |
| 4. Pipeline with data and model versions | Planned |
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
features is 0.024 to 0.052 macro-F1, so the gain is not a random effect of the test sample.

| Model | Macro-F1 (95 % interval) | Accuracy | Correct category in top 3 |
|---|---|---|---|
| 12 × 12 pixel thumbnail + logistic regression | 0.483 (0.466–0.499) | 64.0 % | 80.6 % |
| Frozen MobileNetV3 features + logistic regression | 0.873 (0.855–0.888) | 94.1 % | 98.5 % |
| **Fine-tuned MobileNetV3** | **0.910 (0.896–0.923)** | **96.2 %** | **98.9 %** |

I chose MobileNetV3-Large because it is small (17 MB). It trains in 20 minutes on a GTX 1050 with 2 GB of
memory, and a small network is a good fit for a server without a GPU.

![F1 for each category](reports/figures/image_f1_by_category.png)

**Figure 2.** F1 for each category, from best to worst. The line between the points shows the gain from
fine-tuning. The gain is largest for beds, table/desk and lights. `cabinet_dresser` and `supplement` stay weak:
cabinets look like shelves and tables, and the source labels similar bottles as food or as supplement. Categories
with fewer than 50 test photos have uncertain values.

### When does the system decide alone?

The system fills in a category only when the model confidence is above a limit. I choose the limit without the
test photos, with two rules:

1. At least 97 % of the automatic categories are correct.
2. At least 90 % of products of unknown types (for example, tools) are rejected.

**Table 3.** Effect of the limit. Accuracy alone is not a sufficient rule: it accepts 45 % of unknown products.
I added the second rule after the first evaluation showed this problem. "Unknown products" are 627 photos of five
product types that were not used for training or for the choice of the limit.

| Rule | Limit | Automatic | Correct | Unknown products rejected |
|---|---|---|---|---|
| Accuracy only | 0.364 | 98.2 % | 97.1 % | 55.3 % |
| **Accuracy and unknown products** | **0.765** | **89.4 %** | **99.1 %** | **93.0 %** |

![Accuracy against the share of automatic categories](reports/figures/image_coverage.png)

**Figure 3.** Each point of the line is one possible limit. A strict limit is on the left: few automatic
categories, almost all correct. The orange point is the chosen limit. To the right of it, the accuracy falls
quickly.

### Errors

![Most confident errors](reports/figures/image_errors.png)

**Figure 4.** The 16 most confident errors on the test photos. In at least 7 of them the seller label is wrong and
the model is right: for example, earrings with the label `ring`. The model can therefore also help to find wrong
labels in a catalogue. The other errors are mostly food against supplement.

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
| **Transformer** | **63.9 %** | **54.2 %** | **66.0 %** |
| Transformer and n-gram together | 64.7 % | 54.5 % | 68.9 % |

- **A simple model is almost as good.** The n-gram model is only 1.3 points behind the Transformer. Catalogue
  titles follow fixed patterns, and 19,000 titles are few for a neural network.
- **The category helps** by 1.0 point.
- **I plan to use the Transformer alone in the API.** The combination is 0.7 points better, but it needs a second
  model in memory. The Transformer has 3.8 million parameters and needs 2.4 ms for one suggestion on a CPU.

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

**Table 6.** Response times of the container on a laptop processor (8 threads, no GPU), measured with 400 test photos.
A photo needs four times longer when four sellers send one at the same time, because all photos share one
processor. More traffic needs more containers.

| Request | 1 client: median (95 % below) | 4 clients: median (95 % below) | Requests per second |
|---|---|---|---|
| Photo | 22 ms (25 ms) | 95 ms (105 ms) | about 40 |
| Title | 5 ms (7 ms) | 18 ms (24 ms) | about 200 |

The container uses 450 MB of memory. It gives the same category as the offline evaluation for all 400 photos.

**Decision.** The server uses CPU packages and training uses GPU packages. One lock file holds both sets, so the
versions are fixed. The GPU packages alone would add several gigabytes to the image.

## Run it

You need Linux, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU and about 15 GB of disk space.

```bash
uv sync --extra gpu
mkdir -p data/raw
for name in listings images-small; do
  curl -o data/raw/abo-$name.tar https://amazon-berkeley-objects.s3.amazonaws.com/archives/abo-$name.tar
done

uv run python -m listing_assistant.data            # clean the listings and split by family
uv run python -m listing_assistant.features        # pretrained features, removal of similar photos
uv run python -m listing_assistant.baselines       # two reference models
uv run python -m listing_assistant.train_image     # fine-tuning
uv run python -m listing_assistant.evaluate_image  # reports/image_metrics.json and figures

uv run python -m listing_assistant.titles          # clean the titles
uv run python -m listing_assistant.train_text      # train the Transformer
uv run python -m listing_assistant.evaluate_text   # reports/text_metrics.json and figure

uv run uvicorn listing_assistant.api:app           # API without Docker

uv run pytest
```

## Data credit

Amazon Berkeley Objects (c) Amazon.com, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dataset by Matthieu Guillaumin, Thomas Dideriksen,
Kenan Deng, Himanshu Arora, Jasmine Collins and Jitendra Malik. The figures show photos from this dataset, resized
and padded.
