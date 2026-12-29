# Classifying Persian Traditional Music

Explores 10,632 tracks by 69 Persian artists and predicts whether a track belongs to a traditional (*sonnati*) artist from its Spotify audio features.

## Method

- Exploratory analysis, missing-value handling, scaling and PCA
- Comparison of KNN, decision tree, random forest, AdaBoost, gradient boosting, naive Bayes and MLP
- Linear regression on track popularity

## Results

Random forest performed best in the course notebook. The separate [evaluation script](evaluate.py) repeats the classifier evaluation with a random split and with entire artists held out.

| Evaluation | Accuracy | F1 |
|---|---|---|
| Always predict "not traditional" | 0.64 | – |
| Random forest, random 70/30 split | 0.88 | 0.82 |
| Random forest, artists not seen in training (10 splits) | 0.83 ± 0.03 | 0.73 ± 0.06 |

With a random split, tracks by the same artist can appear in training and test data. The grouped split measures how the model performs on new artists. The script excludes the CSV row index, which the original notebook used as a feature.

## Run

Supply the original course CSV in the repository root as `Spotfiy_Persian_Artists.csv`, using the original spelling.

```bash
python -m pip install -r requirements.txt
python evaluate.py
```

The original local CSV reproduced the reported scores. The [course notebook](persian_music_analysis.ipynb) retains exploratory plots, aggregate results, and Persian commentary. The CSV and saved previews of individual records are excluded.

## Credits

University coursework, Amirkabir University of Technology, 2023.
