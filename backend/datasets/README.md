# Datasets (not included — download them yourself)

No data or trained weights ship with this repo. Place downloads under `datasets/raw/` and convert as below.

| Task | Dataset (search by name) | Notes |
|---|---|---|
| Text | **LIAR** (Wang, 2017) | `train.tsv/valid.tsv/test.tsv`. 6 labels are binarised: pants-fire/false/barely-true = fake, others = real (a design choice). Short statements. |
| Text | **ISOT Fake News** (Univ. of Victoria) | `Fake.csv`, `True.csv`. Known to be easy / source-leaky; the prep script strips the "(Reuters) -" tag. |
| Text | **FakeNewsNet** (Shu et al.) | Use the released CSVs (`politifact_fake.csv`, `gossipcop_real.csv`, ...). Only titles are used here. |
| Image | Any real-vs-fake face/image set, e.g. **140k Real and Fake Faces**, **CIFAKE**, frames from **FaceForensics++** / **Celeb-DF** | Arrange as `datasets/image/{train,val,test}/{real,fake}/*.jpg`. |
| Multimodal | **Fakeddit**, **NewsCLIPpings**, MediaEval VMU | Build `pairs.csv` with `image_path,text,label` (1 = fake). |

Convert text data:
```bash
python -m training.prepare_data --format liar --src datasets/raw/liar --out datasets/text
```
Respect each dataset's license/terms. Video detection reuses the image model on sampled frames, so no separate video set is needed for the MVP.
