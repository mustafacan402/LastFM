# Last.fm | Social recommendation and musical homophily

BLM4150 Social Network Analysis · Mustafa Can and Ahmet Can Dedeağılı

Can friendships recover an unobserved artist profile, and can artist preferences help identify friendships? This branch integrates the [team network analysis](https://github.com/ahmetcandedeagili/lastfm-social-network-analysis) with a Turkish console, persistent SQLite profiles and a self-contained network explorer. The [research notebook](Research.ipynb) walks through the evidence. Measurements use aggregated user–artist play counts. Only the new user's own choices are explicit favorites.

## Main findings

The validation-selected adaptive method achieved **47.92% Precision@5**, 4.97% Recall@5 and 0.5013 NDCG@5 across five outer folds. The fixed log-L2 two-hop reference reached 46.20% Precision@5. Disabling only community support reduced precision by 0.89 percentage points (paired bootstrap interval 0.50 to 1.30 points). The [sensitivity analysis](results/ablation.json) includes both comparisons. These are exploratory results. The search design evolved during analysis, so a new independent dataset would be needed for confirmation.

The final development split selected log counts without user-level rescaling. Channel normalization remains active. For one friend, (α, γ) = (1, .35), for 2–4 friends (0, .35), for 5–9 (.30, .10), and for 10 or more (0, 0). With the bundled database, friends 2, 275 and 428 return Depeche Mode, Duran Duran, New Order, Madonna and ABC. A different live snapshot can change the result.

## Run locally

Python 3.11 on Windows, from this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Baslat.cmd
```

On other systems activate your environment and run `python main.py`. Register with any number of friends, choose artists to get similar people, or skip both to receive the five most popular artists and no friend suggestions. Use these commands without registering:

```sh
python main.py --arkadas "2,275,428"
python main.py --profil 2
python main.py --aday 1200
python main.py --kopru 2
python main.py --ozet
python build_explorer.py
python -m unittest -v
```

The offline [explorer](<LastFM Ag Gezgini.html>) supports user, artist and community lookups. Select a user to simulate choosing that person as your only friend. Hover over a recommendation to inspect channel scores or click it to open the artist. Node colors show friendship groups. Artist scores use separately fitted joint groups. Rebuilding recomputes Louvain and can take several seconds. The link classifier retrains on demand and may take longer.

## How the app chooses

* **Artists.** `social.py` uses log(1 + plays), validation-selected scaling, direct support D, degree-adjusted support H from other neighbors, and mean artist profiles of the friends' joint Louvain groups C. Each channel is L1-normalized. The score is (1−γ)[(1−α)D + αH] + γC. Missing hops back off to available evidence. Popularity fills vacancies. Artist ID resolves ties.
* **Calibration.** `calibrate.py` selects the log-profile scaling (L1, L2, max or none), α and γ by validation NDCG@5 on a separate 80/20 development split (seed 6007), grouped by 1, 2–4, 5–9 and 10+ friends. See [policy](results/policy.json). The outer test folds measure the training procedure with fold-specific parameters. They do not evaluate this exact deployment configuration.
* **New listener to people.** Two and five sampled artists proxy explicit preferences in the evaluation. The app uses the highest mean validation NDCG among personalized methods (two-artist configuration for 1–3 choices, five-artist configuration thereafter). TF-IDF uses artist documents with sublinear tag counts from eligible training users. If tags are missing or unusable it falls back to inverse-frequency artist cosine. Existing friends and self are excluded.
* **Existing users.** `--aday` trains gradient boosting on masked original friendships and scores current non-neighbors with structural, musical, Node2Vec and community features. The score is for ordering candidates, not a calibrated probability. Requires tag assignments. `--kopru` shows diverse audiences with at least 30 listeners. Add an ID to filter for artists present in the user's social groups and absent from their profile.
* **Storage.** The included SQLite demo has seven additional anonymized profiles. Locally added names and selections stay in SQLite. Never commit personal databases or regenerated HTML containing private connections. Evaluation reads only the original tables.

## Reproduce the experiments

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
python network_study.py
python artist_study.py
python discovery.py
python links.py 401 409 419 421 431
python calibrate.py
python summary.py
python ablation.py
```

Allow several minutes. For low-memory systems run `python artist_study.py 0` through `python artist_study.py 4` separately. Notebook viewing needs no recomputation. For execution use Jupyter with the same environment. The original `model.py` and `evaluate.py` remain the legacy reference. The previous three-split reports use a different protocol.

### Reading [summary.json](results/summary.json)

- Five disjoint outer user folds, one inner validation holdout per fold (about 65/15/20 overall). Only training profiles, training friendships and training tag assignments enter models. Each test user supplies the permitted friends or artists. Scores are mean and sample SD across folds. User bootstrap intervals use 2,000 paired samples and cannot account for all network dependence.
- Artist arrays contain Precision@5, Recall@5 and NDCG@5. `methods` compares 16 transform/normalization settings and beta mixtures with up to three friends. `tuned` searches beta and alpha jointly. `direct`, `votes`, `fixed`, `global`, `adaptive` and `popular` use all eligible friends. Fixed means log-L2 with α=.60, γ=0. Budget rows in order: direct, fixed, joint γ=.20, joint γ=.50, validation-selected joint γ, social γ=.20. Random caps use ten draws. The dense subset always has at least ten eligible friends. Controls and stability use one friend. Interval rows are mean, lower and upper for tuned gamma minus fixed, or adaptive minus fixed.
- Preference arrays append Hit Rate@5. Empty truth sets score zero. Missing positions count as misses. Three samples per eligible listener. Degree is a nonpersonalized baseline. Test scores never select weights.
- Link arrays contain ROC-AUC and average precision on balanced pairs. Five repeated edge splits use 70% for graph features, 20% as classifier positives and 10% as test positives. Every known edge is excluded from negatives. Hard pairs in both classes share a visible neighbor. Music is observed for both endpoints. Node2Vec uses six walks of length 20, p=1, q=2, 32 dimensions and five skip-gram epochs. Ranking uses the random-pair classifier and every unseen candidate except self, known edges and classifier training pairs. Only endpoints with held-out positives contribute. AP depends on sampling.
- Full-graph statistics are descriptive. The network null uses 99 Curveball samples after burn-in with preserved row and column counts. Bridge z-scores compare entropy with 2,000 random audiences of identical size. Treat rankings as exploratory. The joint graph uses undirected, log-L1 play edges scaled to match total friendship weight. Modularity values from distinct graph definitions are not directly comparable.

## Data and methods

[Last.fm](https://www.last.fm/) · [HetRec 2011](https://grouplens.org/datasets/hetrec-2011/) by the Information Retrieval Group at Universidad Autónoma de Madrid. **Non-commercial use only.** See [dataset notes](data/dataset_readme.txt). The assignment table retains only user, artist and tag IDs. The original timestamp file is unnecessary. No tags enter the artist recommender.

[Blondel et al., Louvain](https://arxiv.org/abs/0803.0476) · [Grover and Leskovec, node2vec](https://arxiv.org/abs/1607.00653) · [NDCG](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html) · [Curveball](https://doi.org/10.1038/ncomms5114).
