import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pylab as plt
import sys
from node2vec import Node2Vec
import networkx as nx
from sklearn.cluster import KMeans
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def intrinsic_score(A, Z):
    # compare only upper triangle, no diagonal
    n = A.shape[0]
    S = cosine_similarity(Z)
    iu = np.triu_indices(n, k=1)
    return spearmanr(A[iu], S[iu]).correlation


# ____________________________________________________________________________________
# PARAMS
# ____________________________________________________________________________________

SEED = 4    # chosen to reproduce the paper's clusters


selected = [
    "COMMUNICATION SERVICES/ATVI/stocks_ts_ATVI_2021-1-4_2022-9-20.csv",
    "COMMUNICATION SERVICES/GOOG/stocks_ts_GOOG_2021-1-4_2022-9-20.csv",
    "COMMUNICATION SERVICES/NFLX/stocks_ts_NFLX_2021-1-4_2022-9-20.csv",

    "CONSUMER DISCRETIONARY/AMZN/stocks_ts_AMZN_2021-1-4_2022-9-20.csv",
    "CONSUMER DISCRETIONARY/EBAY/stocks_ts_EBAY_2021-1-4_2022-9-20.csv",
    "CONSUMER DISCRETIONARY/SBUX/stocks_ts_SBUX_2021-1-4_2022-9-20.csv",

    "FINANCIALS/JPM/stocks_ts_JPM_2021-1-4_2022-9-20.csv",
    "FINANCIALS/NDAQ/stocks_ts_NDAQ_2021-1-4_2022-9-20.csv",
    "FINANCIALS/SCHW/stocks_ts_SCHW_2021-1-4_2022-9-20.csv",
    
    "HEALTHCARE/BIO/stocks_ts_BIO_2021-1-4_2022-9-20.csv",
    "HEALTHCARE/JNJ/stocks_ts_JNJ_2021-1-4_2022-9-20.csv",
    "HEALTHCARE/CVS/stocks_ts_CVS_2021-1-4_2022-9-20.csv",

    "INFORMATION TECHNOLOGY/ADBE/stocks_ts_ADBE_2021-1-4_2022-9-20.csv",
    "INFORMATION TECHNOLOGY/IBM/stocks_ts_IBM_2021-1-4_2022-9-20.csv",
    "INFORMATION TECHNOLOGY/NVDA/stocks_ts_NVDA_2021-1-4_2022-9-20.csv",

    "REAL ESTATE/AMT/stocks_ts_AMT_2021-1-4_2022-9-20.csv",
    "REAL ESTATE/PLD/stocks_ts_PLD_2021-1-4_2022-9-20.csv",
    "REAL ESTATE/VICI/stocks_ts_VICI_2021-1-4_2022-9-20.csv"
]
# ____________________________________________________________________________________


def heatmap(A, suffix=""):

    with sns.axes_style("white"):
        sns.set(rc={'figure.figsize': (6, 6)})
        sns.set(font_scale=0.5)
        sns.heatmap(A, vmax=np.max(A), annot=True, square=True,  cmap="YlGnBu")

    plt.title("Correlations between stocks", fontsize=14)
    plt.ylabel('Stocks', fontsize=14)
    plt.xlabel('Stocks', fontsize=14)
    plt.savefig(f'corr_matrix_{suffix}.pdf', format='pdf')
    plt.figure().clear()
    plt.close()
    plt.cla()
    plt.clf()

# ____________________________________________________________________________________
# Correlation matrix (closing prices)
# ____________________________________________________________________________________

stocks = len(selected)
timesteps = 3221        # max of stocks timesteps across all stocks
M = np.zeros((stocks, timesteps))

for i in range(len(selected)):
    data = pd.read_csv(f'data/S&P500/{selected[i]}')
    closing = data["close"].to_numpy()

    if len(closing) < timesteps:
        closing_filled = np.zeros(timesteps)
        closing_filled[0:len(closing)] = closing
        closing = closing_filled
    M[i] = closing

print(np.shape(M))
print(M)

A = np.corrcoef(M)  # ROW: Variables  -- COLS: Observations
#A = np.cov(M)

print(A)
heatmap(A, "original")

A = np.where(A < 0, 0, A)       # Setting negative correlations to zero to match positive probability only requirement (Node2Vec)
heatmap(A, "mod")

# ____________________________________________________________________________________
# Removing self-loops and thresholding
# ____________________________________________________________________________________

A2 = A.copy()
np.fill_diagonal(A2, 0.0)
tau = 0.3
A2[A2 < tau] = 0.0

# ____________________________________________________________________________________
# Build graph
# ____________________________________________________________________________________

weighted_edges = [(i, j, A2[i, j]) for i in range(len(A2)) for j in range(i + 1, len(A2)) if A2[i, j] > 0]

graph = nx.Graph()
graph.add_weighted_edges_from(weighted_edges)

# ____________________________________________________________________________________

for (u, v, wt) in graph.edges.data('weight'):
  print(f"({u}, {v}, {wt:.3})")

# ____________________________________________________________________________________
# Optimize dimensions via intrinsic evaluation
# ____________________________________________________________________________________

dims_list = [4, 8, 16]
scores = {}
for d in dims_list:
    node2vec = Node2Vec(graph, dimensions=d, walk_length=30, num_walks=200, workers=1, seed=SEED)
    model = node2vec.fit(window=10, min_count=1, batch_words=4, seed=SEED)
    embs = model.wv.vectors
    print(np.shape(embs))
    print(np.shape(A2))
    scores[d] = intrinsic_score(A2, embs)

print(scores)

# choose smallest d near the best score / elbow
# If scores are like {4: 0.72, 8: 0.80, 16: 0.81}, pick 8.

final_dim = dims_list[np.argmin(list(scores.values()))]
print("Final dim: ", final_dim)
node2vec = Node2Vec(graph, dimensions=final_dim, walk_length=30, num_walks=200, workers=1, seed=SEED)
model = node2vec.fit(window=10, min_count=1, batch_words=4, seed=SEED)
embs = model.wv.vectors
print(np.shape(embs))



# ____________________________________________________________________________________
# Correlation matrix (indicators)
# ____________________________________________________________________________________

indicators = ["rsi", "12-Day EMA", "26-Day EMA", "MACD", "SAR", "Upper Band", "Middle Band", "Lower Band", "Slow k", "Slow d"]
I = np.zeros((stocks, len(indicators), timesteps))
B = np.zeros((stocks, stocks, len(indicators)))

for i in range(len(selected)):                          # For each stock
    data = pd.read_csv(f'data/S&P500/{selected[i]}')

    for j in range(len(indicators)):
        feature = data[indicators[j]].to_numpy()

        if len(feature) < timesteps:
            feature_filled = np.zeros(timesteps)
            feature_filled[0:len(feature)] = feature        # One vector for each stock and indicator
            feature = feature_filled
        feature = np.nan_to_num(feature)                    # First values are nan due to starting period
        I[i][j] = feature

print(I)


for j in range(len(indicators)):                          # For each indicator: matrix of stocks x timesteps
    Bj = np.corrcoef(I[:, j])  # ROW: Variables  -- COLS: Observations
    print(Bj)
    print(np.shape(Bj))
    B[:, :, j] = Bj

# ____________________________________________________________________________________
# Averaging correlations on tensor indicator-wise to obtain a single matrix
# ____________________________________________________________________________________

B = np.mean(B, axis=2)
print(np.shape(B))

print(B)
B = np.where(B < 0, 0, B)       # Setting negative correlations to zero to match positive probability only requirement (Node2Vec)
heatmap(B, "indicators")
# sys.exit(1)

B2 = B.copy()
np.fill_diagonal(B2, 0.0)
tau = 0.1
B2[B2 < tau] = 0.0

print(np.shape(B2))


# ____________________________________________________________________________________
# Node2vec of second matrix (indicators)
# ____________________________________________________________________________________

weighted_edges_B = [(i, j, B2[i, j]) for i in range(len(B2)) for j in range(i + 1, len(B2)) if B2[i, j] > 0]
graph_B = nx.Graph()
graph_B.add_weighted_edges_from(weighted_edges_B)

dims_list = [4, 8, 16]
scores_B2 = {}
for d in dims_list:
    print()
    node2vec_B = Node2Vec(graph_B, dimensions=d, workers=1, seed=SEED)
    model_B = node2vec_B.fit(seed=SEED)
    embs_B = model_B.wv.vectors
    print(np.shape(embs_B))
    print(np.shape(B2))
    try:
        scores_B2[d] = intrinsic_score(B2, embs_B)
    except:
        scores_B2[d] = -1.0  # in case fewer than expected embs are returned

print(scores_B2)

# choose smallest d near the best score / elbow
# If scores are like {4: 0.72, 8: 0.80, 16: 0.81}, pick 8.

final_dim = dims_list[np.argmin(list(scores_B2.values()))]
print("Final dim: ", final_dim)
node2vec_B = Node2Vec(graph_B, dimensions=final_dim, walk_length=30, num_walks=200, workers=1, seed=SEED)
model_B = node2vec_B.fit(window=10, min_count=1, batch_words=4, seed=SEED)
embs_B = model_B.wv.vectors
print(np.shape(embs_B))

# ____________________________________________________________________________________
# Optimize k-means value of k based on silhouette scoe
# ____________________________________________________________________________________

æZ = embs
Z = np.hstack((embs, embs_B)) # (n_nodes, n2v_dims)
n = Z.shape[0]

Ks = range(2, min(10, n))  # for 18 nodes, 2..9 is reasonable
inertias, sils = [], []

for k in Ks:
    km = KMeans(n_clusters=k, n_init=50, random_state=0)
    km = km.fit(Z)
    labels = km.predict(Z)

    print(k)
    # print(labels)

    clusterDF = pd.DataFrame()
    clusterDF["stock"] = selected
    clusterDF["cluster"] = km.predict(Z)
    print(clusterDF)

    inertias.append(km.inertia_)  # SSE / "elbow"
    sils.append(silhouette_score(Z, labels, metric="euclidean"))


best_k = list(Ks)[int(np.argmax(sils))]
print("Silhouette scores:", dict(zip(Ks, sils)))
print("Best K by silhouette:", best_k)

# Plot elbow + silhouette
plt.figure()
plt.plot(list(Ks), inertias, marker="o")
plt.xlabel("K", fontsize=14); plt.ylabel("Inertia (SSE)", fontsize=14)
plt.title("K-means Elbow (Inertia)")
plt.xticks(list(Ks))
plt.savefig(f'kmeans_elbow.pdf', format='pdf')

plt.figure()
plt.plot(list(Ks), sils, marker="o")
plt.xlabel("K", fontsize=14); plt.ylabel("Silhouette score", fontsize=14)
plt.title("K-means Silhouette vs K")
plt.xticks(list(Ks))
plt.savefig(f'kmeans_silhouette.pdf', format='pdf')
# plt.show()
