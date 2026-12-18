# LastFM

How much can a few friendships tell us about a new listener’s taste? This project uses Python and NetworkX to recommend artists to listeners with no play history, suggest people with shared favorites, and explore friendship communities in the HetRec 2011 Last.fm 2K dataset.

## Explore the network

Download [LastFM Ag Gezgini.html](<LastFM Ag Gezgini.html>) and open it in a browser. The file contains the full graph and works offline. The interface is in Turkish.

- Choose **Kullanıcı** and enter **1200** to inspect one listener’s friends and artists.
- Choose **Sanatçı** and enter **51** to see the listeners of Duran Duran.
- Select **Topluluk** or click a color in the legend to inspect a Louvain community and its internal friendships.

Drag to pan, scroll to zoom, and click a node to explore its connections. **Tüm ağı göster** restores the full view.

## Run the console app

Use Python 3.11. In Windows PowerShell, run these commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Baslat.cmd
```

On macOS or Linux, create a virtual environment, install the requirements, and start the app with its Python interpreter.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

Enter a profile name and choose a starting point.

| Option | Input | Result |
| --- | --- | --- |
| 1 | Friend IDs such as `2,275,428` | Artists supported by friends and their neighbors |
| 2 | Favorite artist IDs such as `51,72` | Potential friends ranked by cosine similarity of artist sets |
| 3 | No preferences | Five artists with the most distinct listeners |

Type `liste` to browse IDs or `ara Madonna` to search by name in the artist menu. Registration saves the profile to SQLite and rebuilds the HTML explorer. Reload the browser to see the new node.

## How artist ranking works

Each listener contributes equal total weight. Half of the weight is shared evenly across their artists. The other half follows log-transformed play counts. Each selected friend also distributes a vote across eligible neighbors outside the selected group. The model normalizes both sets of scores and combines **40% direct support** with **60% second-hop support**, using the weight selected on validation data. When only one source is available, it receives the full weight.

## Evaluation

The main experiment splits the original 1,892 users into 1,324 training, 284 validation, and 284 test users. Each test listener supplies up to three randomly selected friends from the training graph. The model ranks 14,186 artists observed in training. The complete hidden listening profile provides the reference set.

| Method | Precision@5 | Recall@5 | NDCG@5 |
| --- | ---: | ---: | ---: |
| Global popularity | 27.04% | 2.79% | 0.2810 |
| Direct friend votes | 38.87% | 4.00% | 0.4073 |
| Two-hop network | **46.62%** | **4.78%** | **0.4817** |

On average, 2.33 of the five recommended artists appeared in the hidden profile. The dataset records at most 50 artists per listener. These metrics measure recovery of recorded preferences. Friend suggestions use a separate similarity heuristic and have yet to be evaluated against hidden friendships.

See the full results for seeds [42](results/evaluation.json), [17](results/seed17.json), and [73](results/seed73.json). With the virtual environment active, run the following commands to reproduce the experiment or inspect the network.

```sh
python main.py --ozet
python main.py --arkadas "2,275,428" --k 5
python evaluate.py --seed 42
python -m unittest -v
python build_explorer.py
```

## Data and attribution

The original data contains 17,632 artists, 12,717 undirected friendships, and 92,834 user–artist listening records. The demo database includes seven additional profiles with names replaced by numerical labels. The evaluation reads the original tables in `data/`. Keep your working copy of `profiles.sqlite3` local after adding personal profiles.

The Information Retrieval Group at Universidad Autónoma de Madrid prepared the [HetRec 2011 dataset](https://grouplens.org/datasets/hetrec-2011/) using [Last.fm](https://www.last.fm/) data. The data is available for non-commercial use. See the [original dataset notes](data/dataset_readme.txt) for terms and attribution.

Developed as part of the BLM4150 Social Network Analysis project by Mustafa Can and Ahmet Can Dedeağılı. [Team analysis notebook and project proposal](https://github.com/ahmetcandedeagili/lastfm-social-network-analysis)
