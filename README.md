# Listing assistant for an online marketplace

[![tests](https://github.com/asgrishina/listing-assistant/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/asgrishina/listing-assistant/actions/workflows/tests.yml)

A seller uploads a product photo. The system suggests the category and completes the title.

**[Try the demo page](https://asgrishina.github.io/listing-assistant/).** It runs in your browser, and your photos stay
on your device.

**Problem.** Sellers choose categories and type titles by hand. This is slow, and a product in the wrong
category is hard to find.

**Result.** The system fills in the category for 90 % of new product photos, and 99 % of these categories agree with the
seller label. It sends the other photos to the seller for a manual choice. The suggested words can save up to 64 % of the
key presses for a title. In an A/B test with 1,800 simulated sellers, the final image model reduced the products with
manual category work from 30 % to 19 %.

![The demo page with a photo of a sofa](reports/figures/demo_page.png)

**Figure 1.** The demo page (section 6). The visitor clicked on the first example photo. The assistant filled in the
category, and the bars show how sure it is. Below the title are the suggested words. The last line counts the key presses
that the visitor saved.

**Table 1.** Parts of the project. The last column shows the most important result of each part.

| Part | Methods and tools | Result |
|---|---|---|
| [1. Image classifier](#1-image-classifier) | Data cleaning, PyTorch, fine-tuned MobileNetV3 | Macro-F1 0.910 for 29 categories. A simpler model has 0.881 |
| [2. Title autocomplete](#2-title-autocomplete) | Small Transformer, n-gram model | 63.9 % of the key presses saved. The n-gram model saves 62.6 % |
| [3. REST API](#3-rest-api) | FastAPI, Docker | 22 ms for a photo without a GPU |
| [4. Pipeline and versions](#4-pipeline-and-versions) | DVC, MLflow, Prefect, GitHub Actions | One command repeats all steps. A quality gate rejects worse models |
| [5. A/B test and monitoring](#5-ab-test-and-monitoring) | Test plan, statistics, Prometheus, Grafana | Manual category work falls from 30 % to 19 % (simulated sellers) |
| [6. Demo page](#6-demo-page) | ONNX Runtime, JavaScript | Same category as the Python code for 499 of 500 photos |

```mermaid
flowchart LR
    data["Product data<br>147,702 listings"] --> training["Training pipeline<br>DVC, MLflow, Prefect"]
    training --> gate{"Quality<br>gate"}
    gate --> api["REST API<br>FastAPI, Docker"]
    gate --> page["Demo page<br>ONNX Runtime"]
    sellers["Simulated sellers<br>A/B test"] --> api
    api --> dashboard["Dashboard, alerts<br>Prometheus, Grafana"]
```

**Figure 2.** How the parts work together, from left to right. The pipeline makes two models from the product data. Only
models that pass the quality gate go to the API and to the demo page. The dashboard shows how the API works for the
sellers.

**Main lessons**

- **Check the test data first.** The train and test data contained almost identical photos. Without the removal of 2,065
  train photos, the test would be too easy (section 1).
- **Compare with a simple model.** The n-gram model is only 1.3 points behind the Transformer (section 2).
- **Repeat your own results.** The second training showed that one of my baselines was not stable, and that my quality
  gate was too strict (section 4).

## 1. Image classifier

### Data

The source is [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html):
147,702 real product listings with photos. I use 29 categories.

![One photo for each category](reports/figures/image_categories.png)

**Figure 3.** One train photo for each of the 29 categories. Most photos have a white background, but rugs
and some furniture appear in a room. Photos from a phone camera are not in the data.

The raw data has problems that would make the results wrong. Table 2 shows each problem and the solution.

**Table 2.** Data problems. The last two rows matter most: without them, the test would be too easy.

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

**Table 3.** Test results. The fine-tuned network is the best model. The 95 % interval of its gain over frozen
features is 0.016 to 0.041 macro-F1, so the gain is not a random effect of the test sample.

| Model | Macro-F1 (95 % interval) | Accuracy | Correct category in top 3 |
|---|---|---|---|
| 12 × 12 pixel thumbnail + logistic regression | 0.485 (0.468–0.502) | 64.1 % | 80.5 % |
| Frozen MobileNetV3 features + logistic regression | 0.881 (0.864–0.896) | 94.4 % | 98.6 % |
| **Fine-tuned MobileNetV3** | **0.910 (0.894–0.922)** | **96.0 %** | **98.7 %** |

I chose MobileNetV3-Large because it is small (17 MB). It trains in about 23 minutes on a GTX 1050 with 2 GB of
memory, and a small network is a good fit for a server without a GPU.

![F1 for each category](reports/figures/image_f1_by_category.png)

**Figure 4.** F1 for each category, from best to worst. The line between the points shows the gain from
fine-tuning. The gain is largest for cabinets, tables, shelves, lamps and planters. For a few small categories, such
as light bulbs, the frozen features are slightly better. `cabinet_dresser` and `supplement` stay weak: cabinets look
like shelves and tables, and the source labels similar bottles as food or as supplement. Categories with fewer than
50 test photos have uncertain values.

### When does the system decide alone?

The system fills in a category only when the model confidence is above a limit. I choose the limit without the
test photos, with two rules:

1. At least 97 % of the automatic categories are correct.
2. At least 90 % of products of unknown types (for example, tools) are rejected.

**Table 4.** Effect of the limit. Accuracy alone is not a sufficient rule: it accepts 46 % of unknown products.
I added the second rule after the first evaluation showed this problem. "Unknown products" are 627 photos of five
product types that were not used for training or for the choice of the limit.

| Rule | Limit | Automatic | Correct | Unknown products rejected |
|---|---|---|---|---|
| Accuracy only | 0.358 | 98.4 % | 97.0 % | 54.4 % |
| **Accuracy and unknown products** | **0.737** | **89.7 %** | **99.0 %** | **91.4 %** |

![Accuracy against the share of automatic categories](reports/figures/image_coverage.png)

**Figure 5.** Each point of the line is one possible limit. A strict limit is on the left: few automatic
categories, almost all correct. The orange point is the chosen limit. To the right of it, the accuracy falls
quickly.

### Errors

![Most confident errors](reports/figures/image_errors.png)

**Figure 6.** The 16 most confident errors on the test photos. The first line above each photo is the seller label,
and the line with the arrow is the answer of the model. In at least 9 photos the seller label is wrong and the model
is right: for example, batteries with the label `food` and earrings with the label `ring`. The model can therefore
also help to find wrong labels in a catalogue. Most of the other errors are food against supplement.

### Limits

- The photos come from a professional catalogue. The accuracy on phone photos will be lower, and I did not
  measure it.
- The labels contain errors (Figure 6), so the scores are approximate.
- Some fabric samples with a pattern remain in the furniture categories.
- Most products are Amazon's own brands. Other sellers can have different products.

## 2. Title autocomplete

While the seller types, the system shows three words that can come next. The model also gets the category from
the photo, so the same start of a title gives different suggestions (Table 5).

**Table 5.** Best three suggestions of the Transformer for the same text in different categories. Compare the rows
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

**Table 6.** Key presses saved on the test titles. "New titles" are the 24 % of test titles that share less than half
of their words with any train title. The Transformer is better than the n-gram model, and the difference is larger
for new titles. The 95 % interval of the values for all titles is about ±0.3 percentage points.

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

**Figure 7.** Key presses saved for each category, from best to worst. The line shows the gain of the Transformer over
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

The website of the marketplace needs two answers, so the API has two functions (Table 7).

**Table 7.** Functions of the API. The answer for a photo always contains the best three candidates, so that the seller
can choose quickly when the model is not sure.

| Request | Input | Answer |
|---|---|---|
| `POST /category` | Photo (up to 10 MB) | Category, and the best three candidates with their confidence |
| `POST /title` | Typed text and category | Up to three words that complete the text or come next |

Section 5 uses two more addresses: `POST /listing` records a published product, and `GET /metrics` gives the live
measurements.

If the confidence is below the limit from Table 4, `category` is empty and the seller chooses from the candidates.
Damaged images, files that are too large and unknown categories get a clear error. The API corrects the rotation of
phone photos and puts transparent images on a white background, because the model learned from such photos.

```bash
# Download the trained models (56 MB) into models/ and demo/models/
curl -L https://github.com/asgrishina/listing-assistant/releases/latest/download/models.tar.gz | tar -xz

docker build -t listing-assistant .
docker run --rm -p 8000:8000 listing-assistant


# In a second terminal
curl -F photo=@demo/examples/sofa.jpg localhost:8000/category
curl -H 'content-type: application/json' \
  -d '{"text": "Modern Round ", "category": "table_desk"}' localhost:8000/title
# {"words":["End","Coffee","Nightstand"]}
```

The page `localhost:8000/docs` lets you try both functions in the browser. The dashboard from
section 5 uses the same port. If Docker reports `port is already allocated`, first stop the dashboard with
`docker compose down`.

**Table 8.** Median response times of the container on a laptop processor (8 threads, no GPU) with 400 test photos.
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

**Table 9.** Tools of the pipeline.

| Tool | Task |
|---|---|
| [DVC](https://dvc.org) | Knows the steps (Figure 8), runs only the steps that changed, and stores each version of the data files and models |
| [MLflow](https://mlflow.org) | Records the settings and the learning curve of each training |
| [Prefect](https://www.prefect.io) | Runs the retraining on a schedule and applies the quality gate |
| [GitHub Actions](.github/workflows/tests.yml) | For each push: checks the code and the alert rules, runs the tests, tests the demo page in three browsers, builds the container and sends a request to it. If all this passes on `main`, publishes the demo page |

```mermaid
flowchart LR
    download --> images --> features --> train_image --> evaluate_image
    features --> baselines --> evaluate_image
    images --> titles --> train_text --> evaluate_text
    train_image & evaluate_image & train_text --> export_demo
```

**Figure 8.** Steps of the pipeline. An arrow means "is an input for". If I change only the title model, DVC runs only
`train_text`, `evaluate_text` and `export_demo`. All steps together need about one hour.

### Quality gate

The flow in [retrain.py](src/listing_assistant/retrain.py) runs the steps and compares the test results with the last
accepted version. If one value of Table 10 falls by more than the permitted loss, the flow restores the old models,
reports and data. It also does this when a step fails.

**Table 10.** Values of the quality gate, and the result when I repeated all steps. The first three columns show that
the results are reproducible. The permitted loss is two standard errors of the value on the test data, rounded up. A
smaller change can be chance.

| Value | First training | Repeated training | Permitted loss |
|---|---|---|---|
| Macro-F1 of the image model | 0.910 | 0.910 | 0.015 |
| Correct automatic categories | 99.1 % | 99.0 % | 0.5 points |
| Share of automatic categories | 89.4 % | 89.7 % | 1 point |
| Unknown products rejected | 93.0 % | 91.4 % | 2.5 points |
| Key presses saved | 63.9 % | 63.9 % | 0.5 points |

**Table 11.** Tests of the flow. After the second and the third test, the checksums of all models, data tables and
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
- The stored versions are only on my computer. The [latest release](https://github.com/asgrishina/listing-assistant/releases/latest)
  contains the current models, but not the data and the older versions.

## 5. A/B test and monitoring

**The sellers in this section are simulated.** This project has no real users. The photos, titles and categories are the
test data of sections 1 and 2, but I invented the behaviour of the sellers (Table 12). The section shows the method. It
does not prove the size of the gain in a real marketplace.

### Question

The fine-tuned network needs about 23 minutes of training on a GPU. The simple model (frozen features) trains in about
one minute. Both answer a photo in the same time. Is the network worth the longer training?

- **Version A** is the simple model, and **version B** is the fine-tuned network. Each version has its own confidence
  limit, chosen with the same two rules (section 1). On the test photos, A fills in 78.6 % of the categories and
  B 89.7 %, and 99 % of them are correct for both.
- **Main measure:** share of the products with manual category work. The seller must choose the category because the model
  is not sure, or must correct a wrong one.

I did not test the combined title model from section 2. Its gain is only about half a key press for each title, and a
test would need about 9,300 sellers to find it.

**Table 12.** Invented behaviour of the simulated sellers. The third row matters most: a wrong category that nobody
notices is not manual work, but it makes the product hard to find. Therefore, Table 13 checks it separately.

| Behaviour | Assumption |
|---|---|
| Products of one seller | 2 to 8 |
| Products that fit no category | 10 % |
| The seller notices a wrong category | In 70 % of the cases on average, different for each seller |
| The seller uses the title suggestions | 30 % of the sellers, who look at the screen before 60 % of the key presses on average |

### Plan

I fixed the [plan](reports/ab_plan.json) before the test, in a separate commit.

- **Split.** A hash of the seller name selects the version. The same seller always gets the same version.
- **Number of sellers.** A gain below 3 points is not worth the longer training. To find a gain of 3 points with 80 %
  probability, the test needs 1,800 sellers.
- **One decision, at the end.** I checked the plan with 4,000 simulated tests. If both groups get the same model, the
  test reports a false difference in 5.3 % of the cases, as planned. If I looked at the result after every 200
  sellers and stopped at the first significant difference, this would happen in 18.5 % of the cases.

### Result

**Table 13.** Result of the test with 892 sellers in group A and 908 in group B. The network must pass all five
rules. "Difference" is B minus A, with the 95 % interval in brackets.

| Rule | A | B | Difference | Passed |
|---|---|---|---|---|
| The split of the sellers is fair | 892 sellers | 908 sellers | p = 0.72 | Yes |
| Less manual work, and the difference is not chance | 29.6 % | 18.8 % | −10.8 points (−12.7 to −8.9) | Yes |
| The gain is at least 3 points | | | 10.8 points | Yes |
| At most 1 point more products in a wrong category | 0.32 % | 0.83 % | 0.51 points (0.16 to 0.85) | Yes |
| Waiting time of 95 % of the photos: at most 50 ms longer | 152 ms | 151 ms | −1 ms | Yes |

![Gain while the sellers arrive](reports/figures/ab_test_gain.png)

**Figure 9.** Gain of version B while the sellers arrive. The line is the gain, and the blue area is its 95 % interval.
After 500 sellers the gain looked like 14 points, but the final value is 10.8 points: an early look can mislead. The
area becomes narrower with more sellers, and at the end it is completely above the smallest useful gain (dashed line).

**Decision.** The network passes all five rules, so version B is now the standard setting for all sellers. It removes more
than a third of the manual category work. The offline results predict a gain of 9.9 points, which is inside the interval.

**One value needed a closer look.** Version B published more products in a wrong category. The difference is inside the
permitted limit, but it is larger than chance normally gives (p = 0.004). Both models suggested a wrong category almost
equally often: A for 1.5 % of the products and B for 1.7 %. But the sellers in group B overlooked 38 of these errors, when
24 were expected. The simulated sellers do not know their version, so this was chance. The prediction for 100,000 sellers
confirms it: 0.52 % for A and 0.50 % for B. In a company, I would release version B and check a sample of the
products by hand for some more weeks.

### Monitoring

Prometheus reads the measurements of the API every 5 seconds and checks four [alert rules](monitoring/alerts.yml): the API
does not answer, server errors, slow photos, and few automatic categories. Grafana shows them on a dashboard.

The last alert is the most important one for a model. In production nobody knows the true categories, so the accuracy is
not visible. But if sellers send new kinds of products, the model is less often sure, and this is visible within minutes.
To test the alert, I sent normal sellers first, and then a second wave in which half of the products fit no category.

![Dashboard](reports/figures/dashboard.png)

**Figure 10.** The dashboard in this test: normal sellers until 12:13, then the second wave. Read the two charts below the
numbers first. Left: the share of automatic categories falls from 78 % to 45 % when the unknown products arrive. It
crosses the dashed line, and the alert at the bottom right starts about 2 minutes after the start of the wave. Right:
version B (blue) always needs less manual work than version A (orange), but unknown products give work with both
versions.

I also compared the dashboard with the event log of the API. In my first version, the dashboard showed an answer time of
217 ms when the log had 172 ms, because the API counted the times in steps that were too large. With smaller steps, both
show the same time (about 150 ms).

### Limits

- The sellers use the same test photos as section 1. The test therefore cannot show problems with new photos, for example
  from phones.
- The simulation knows the true category of each product. In a company, a person must check a sample of the products.
- A real test must run for complete weeks, because sellers can behave differently on weekends.
- The alerts are visible on the dashboard only. Nobody gets a message.

## 6. Demo page

You can try both models on the [demo page](https://asgrishina.github.io/listing-assistant/). You upload a product photo or
use an example. The page suggests the category and completes the title (Figure 1).

### The models run in the browser

The page has no server. The browser downloads the two models (16 MB) and ONNX Runtime (3 MB), a library that runs neural
networks on many systems. This has two advantages:

- A host for simple files is sufficient. GitHub Pages serves the folder [demo](demo) for free, and the page is always
  available.
- The photo and the text stay on the device of the visitor.

It also has a risk. The browser needs a second version of the code in JavaScript, and a small difference from the Python
code can make the answers worse without an error message. I use three measures against this:

- The complete preparation of the photo (size, white border, colour scale) is a part of the model file, so the browser
  cannot do it differently.
- After each push, GitHub opens the page in Chromium, Firefox and WebKit (the base of Safari) and compares its answers
  with the Python code. This test uses small models with random weights.
- [check_demo.py](src/listing_assistant/check_demo.py) makes the same comparison with the trained models (Table 14).

**Table 14.** The page and the Python code answer the same questions: 500 photos and 500 unfinished titles from the test
data. A perfect result is 500. One photo differs, because its confidence of 0.738 is almost exactly at the limit. The
page stores the weights with 16 bits instead of 32. This halves the download and changes a confidence by 0.007 or less.

| Browser | Same category | Same best candidate | Same three words | Median time for a photo |
|---|---|---|---|---|
| Chromium | 499 | 500 | 500 | 46 ms |
| Firefox | 499 | 500 | 500 | 53 ms |

### Limits

- The page reduces large photos to 1,024 pixels first, because a phone has little memory. In a separate check with 60
  large photos, the category was always the same, but the confidence changed by up to 0.03.
- I did not test the page on a real phone.
- I selected the eight example photos to show sure and unsure answers. They are not a random sample.

## Run it

With the trained models (section 3), you can start the API and the demo page without a GPU and without the data. To repeat
all steps, you need Linux, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU and about 20 GB of disk space. The tests also
run without a GPU, if you use `--extra cpu` in the first command.

```bash
uv sync --extra gpu
uv run dvc repro                                   # download the data (3 GB) and run all steps
uv run playwright install --only-shell chromium firefox     # browsers for the test of the demo page
uv run pytest

uv run uvicorn listing_assistant.api:app           # API without Docker
docker compose up --build                          # API with dashboard on localhost:3000
uv run python -m listing_assistant.simulate_sellers --sellers 100     # traffic for the dashboard
uv run python -m http.server 8080 --directory demo          # demo page on localhost:8080
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db    # training records on localhost:5000
```

The A/B test, with its plan and its analysis:

```bash
uv run python -m listing_assistant.ab_test plan
docker compose down --volumes                      # start with an empty event log
SHARE_B=0.5 docker compose up --build -d
uv run python -m listing_assistant.simulate_sellers --sellers 1800
docker compose cp api:/app/logs/events.jsonl reports/ab_events.jsonl && gzip -nf reports/ab_events.jsonl
uv run python -m listing_assistant.ab_test analyse
```

Retraining with the quality gate, once or each Monday:

```bash
uv run python -m listing_assistant.retrain

uv run prefect server start                        # in a second terminal, page on localhost:4200
PREFECT_API_URL=http://127.0.0.1:4200/api uv run python -m listing_assistant.retrain --serve
```

If the computer stops during a retraining, go back to the last version with
`git restore dvc.lock reports && uv run dvc checkout --force`.

Publish new models as a release, and then update the demo page:

```bash
tar -czf models.tar.gz --owner=0 --group=0 models demo/models
gh release create v1.1 models.tar.gz
gh workflow run tests.yml                          # runs the tests, then publishes the page
```

## Licence and data credit

The code has the [MIT licence](LICENSE). The trained models learned from the dataset below, and the image models start
from the MobileNetV3 weights of [torchvision](https://github.com/pytorch/vision#pre-trained-model-license). The terms of
these two sources also apply to the models.


Amazon Berkeley Objects (c) Amazon.com, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Dataset by Matthieu Guillaumin, Thomas Dideriksen,
Kenan Deng, Himanshu Arora, Jasmine Collins and Jitendra Malik. The figures and the demo page show photos from
this dataset, resized and padded.
