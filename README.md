# 🎥 Deep Video Recommender

A PyTorch neural network that predicts the next video a user will watch, from their watch history, recent searches and context. It is a simplified version of YouTube's candidate generation model.

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)

![Hit rate of the model compared with random and most-popular baselines](docs/images/results.png)

## Highlights

- **2.6× better than recommending popular videos**, and 16× better than random, on HR@10.
- **Learned embeddings** for users, videos and search words, trained together with the network.
- **No future information:** popularity and virality are computed only from days before each event.
- **Complete experiment:** data generation, tuning, baselines, ablation and a [two-page report](report.pdf).
- **Reproducible:** fixed random seeds, with the dataset and trained weights included.

> The dataset is **synthetic**. It imitates a video platform, so real data would give lower scores.

## Model

![Model architecture](docs/images/architecture.png)

The model has 294,480 parameters. It is trained with cross-entropy loss and Adam, and the version with the best validation HR@10 is kept.

## Results

Measured on the last watched video of each of the 2,000 users.

| Method | HR@1 | HR@5 | HR@10 | HR@20 | MRR |
|---|---:|---:|---:|---:|---:|
| Random | 0.003 | 0.013 | 0.025 | 0.050 | 0.016 |
| Most popular | 0.041 | 0.106 | 0.153 | 0.212 | 0.085 |
| **This model** | **0.116** | **0.302** | **0.400** | **0.540** | **0.212** |

**HR@K** is how often the correct video appears in the top K suggestions. **MRR** is higher when the correct video is ranked closer to the top.

### Which inputs matter?

![HR@10 when each input is removed](docs/images/ablation.png)

Searches help the most, because in this data they describe the next video. Removing watch history changes little, since the user embedding already captures each user's favourite topics.

### Example recommendations

| User's favourite topics | Topics of the top 5 suggestions | Actually watched next |
|---|---|---|
| Cooking | Cooking ×5 | Cooking |
| Comedy | Comedy ×3, fitness, news | Comedy |
| Football, fitness | Fitness ×5 | Fitness (exact video ranked 5th) |

### Training

![Training loss, validation loss and validation HR@10](training_curves.png)

Validation HR@10 peaks at epoch 8 of 20. The model overfits after that, so the epoch 8 weights are the ones used.

## Dataset

| | |
|---|---|
| Users | 2,000, each with 1 or 2 favourite topics |
| Videos | 400 in 10 topics, about 10% of them viral |
| Watch events | 73,769 over 180 days, about half with a search |
| Split | 63,769 training, 2,000 validation and 2,000 test examples |

![Views per video and events per user](docs/images/dataset.png)

## Getting started

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook recommender.ipynb
```

Run all the cells in order. The notebook uses a GPU if one is available and also works on a CPU. To generate the data again, delete `data/watch_log.csv` first.

## Project structure

```text
├── recommender.ipynb       # Data, model, training and evaluation
├── report.pdf              # Technical report
├── training_curves.png     # Created by the notebook
├── data/                   # Synthetic users, videos and watch log
├── results/
│   ├── model.pt            # Trained weights
│   ├── test_results.csv    # Test scores
│   └── tuning.csv          # Hyperparameter search
├── docs/images/            # README images
└── requirements.txt
```

## Limitations and next steps

- **Test on real data.** The synthetic searches are closely tied to the next video, which makes the task easier.
- **Scale up.** Scoring every video works for 400 of them. Millions would need sampled softmax and nearest-neighbour search.
- **Improve the history input.** A GRU or attention layer could replace simple averaging.
- **Handle new users.** Each user needs a learned embedding, so unseen users are not supported yet.

## Reference

Covington, P., Adams, J., & Sargin, E. (2016). *Deep Neural Networks for YouTube Recommendations*. RecSys '16.
