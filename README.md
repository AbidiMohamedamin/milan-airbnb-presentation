# Can Milan's Airbnb listings be grouped into distinct profiles?

Course project in Scientific Data Visualisation.

**Authors:** Mohamed Amine Laabidi, Amaliia Davletbaeva

## Result

On 21,296 listings, K-means with K = 3 on seven standardised features gives three descriptive profiles:

| Profile | Share | Median nightly price |
|---|---|---|
| Long stay | 12 % | €89 (quoted for about 31 nights, so not directly comparable) |
| Typical short stay | 68 % | €155 |
| Larger homes | 20 % | €250 |

The profiles are very stable under resampling but overlap (silhouette 0.26).

## Contents

- `Milan Airbnb Presentation.pptx`: the presentation
- `code/Milan_clustering.ipynb`: the analysis, with outputs
- `code/build_notebook.py`: writes and runs the notebook
- `code/deck_figures.py`: draws the charts and maps used in the presentation
- `code/deck_data.py`: values behind some of those charts (stability, Ward, surrogate models)
- `code/pca_experiment.py`: side experiment, clustering on principal components

## Run

Put the data in `data/` (see `data/README.md`), then:

```
pip install -r requirements.txt
cd code
python build_notebook.py
python deck_data.py
python deck_figures.py     # charts go to code/outputs/deck/
python pca_experiment.py   # optional
```

Data: Inside Airbnb (CC BY 4.0).
