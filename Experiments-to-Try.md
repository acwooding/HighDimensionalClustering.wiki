Here are my takeaways from fruitful conversations this week that stemmed from Valerie's excellent talk on her experiments with improving high dimensional clustering (slides here: https://github.com/vpoulin/HighDimensionalClustering/blob/master/reports/Clustering_High_Dimensional_Data_2.pptx results here: https://github.com/vpoulin/HighDimensionalClustering/blob/master/reports/EmpiricalStudyResults.md), and further discussions over the course of this past week. I'd been hoping to think about this for a while, and I finally had the chance to spend a couple of days loading these problems into my head, so I'd like to write it down while it's fresh.

Everything I say below is a rough approximation of what's (hopefully) morally true to make this easier to write down. In other words, what follows comes with a giant red asterix, with intention of making it easier to highlight what I'd like to try out. Let's start with some background on what the talk was about from lens of introducing the experiments and problems I think are interesting.


## Rough Description of UMAP+HDBSCAN
I'm going to think of UMAP+HDBSCAN as a series of algorithmic steps that go from $X \rightarrow U(X) \rightarrow V(X)  \rightarrow Y  \rightarrow \mathcal{C}$. Let's define those steps. (I won't define everything here, see the UMAP paper https://arxiv.org/abs/1802.03426 for proper definitions). In what follows, $k$ is a fixed positive integer. Usually small-ish as it defines the size of the local neighbourhood we are considering.

### Step 1: $X \rightarrow U(X)$
 Create the weighted, directed $k$-nearest neighbour graph: This step takes a set $X$ with a with a suitably defined distance $d$ (satisfying the properties of an extended pseudo-metric space) to $U(X)$, a weighted, directed, $k$-nearest neighbour graph. $U(X)$ is the union of all of the edges of the form $x \to x_i$ of weight $w_i$
<img src="https://user-images.githubusercontent.com/36967030/221370585-e9df2236-ce7f-467d-8ef8-9cc55816c8cc.jpg" width="300" alt="knn-mini-graph">

for all $x \in X$ where $\{x_1, \ldots, x_k\}$ are the nearest neighbours of $x$ and the edges weight $w_i$ is a suitable normalization of the distance $d(x, x_i)$. In this way, this step turns the set $X$ into a weighted, directed graph $U(X)$ with weighted adjacency matrix $A$.

Intuitively, if $X$ lives on a manifold (say locally $\mathbb{R}^n$) the idea is for $k$ to determine a local patch around $x$. In this way, $k$ is a guess at the largest reasonable size so that for each $x$, its mini-graph looks like a patch in $\mathbb{R}^n$ where the (normalized) distance on the manifold matches the distance in $\mathbb{R}^n$. Depending on how flat the manifold is, $k$ can be bigger or smaller since $k$ is a global parameter. (We'll see later that the intuition from differential geometry is ultimately a red herring, but I still find it helpful to picture it this way in my head. Besides, it's in the name Uniform Manifold Approximation and Projection). In this way, this step throws away all of the information about $X$ that can not be seen by these local neighbourhoods.

### Step 2: $U(X) \rightarrow V(X)$
Symmetrize the graph $U(X)$ or glue edges together: In the graph $U(X)$ there are at most two edges between two points $x$ and $y$, and the edge weight $w(x, y)$ does not have to equal $w(y, x)$. $U(X)$ is the disjoint union of the neighbourhoods. In order to consistently embed $U(X)$ into Euclidean space, we need $d(x, y) = d(y, x)$, in other words, we need to symmetrize. Morally speaking, we're trying to start gluing together the neighbourhoods by gluing edges together.

There are a few options for this. Borrowing from fuzzy set theory, the UMAP paper describes how and why UMAP uses a fuzzy union of of the edges. This amounts to computing the adjacency matrix $B$ of $V(X)$ as $B = A + A^T - A * A^T$ where $*$ is entry-wise multiplication. Another option which Valerie used in her experiments that she presented in her talk is fuzzy intersection.

### Step 3: $V(X) \rightarrow Y$
Projecting $V(X)$ onto $\mathbb{R}^m$ or embedding the graph $V(X)$ into $\mathbb{R}^m$: For a low(er) dimension $m$, the final step of UMAP is to create $Y \subset \mathbb{R}^m$, an embedding of the nodes of $V(X)$, which by virtue of the steps $X \rightarrow U(X) \rightarrow V(X)$ is also a projection/embedding of $X$ and $U(X)$. According to the UMAP paper, $Y$ is solved for by taking initializing the embedding with a spectral embedding (determined by $B$) and the optimizing a force-directed graph layout where the attracting and repulsive forces are chosen so that a solution will minimize the fuzzy set cross entropy between $(V(X), w_X)$ where $w_X$ is the weights of $V(X)$ considered as a fuzzy set membership function, and $(V(Y), w_Y)$ where $w_Y$ is the fuzzy set membership function coming from the weights of $V(Y)$.

Back to our manifold example, we've now projected our glued together neighbourhoods into a consistent ambient space Euclidean space of dimension $m$. Note that $m$ is often less than the intrinsic dimension of the manifold that $X$ was on, so there is some deformation that will happen at this stage. It does it in a way that seeks to preserve the local neighbourhood information encoded by $U(X)$ and $V(X)$ as best as it can.

This is the end of the UMAP steps.

### Step 4: $Y \rightarrow \mathcal{C}$
Cluster $Y$ using HDBSCAN: This is a hierarchical density based method for clustering that is well described here: https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html . I won't attempt to explain it here, but I'll make a couple of notes that will be relevant later. HDBSCAN is a true clustering algorithm in that it is **not** a partioning. It will happily refuse to cluster uncluserable points. Two, the implementation of HDBSCAN also uses an $\ell$-nearest neighbour graph to create $\mathcal{C}$.

## The Motivating Question

In Leland's talk here: https://math.sci.uwo.ca/~jardine/TDA-2022-recordings/McInnes-01.mp4 and initial experiments here: https://gist.github.com/lmcinnes/24ed5c22c80125be5133811d677eae7b , he poses some questions about clustering high dimensional data that stem from the observation that UMAP+HDBSCAN seems to perform quite well as a high dimensional clustering algorithm. High dimensional clustering is hard and fraught with peril because of the curse of dimensionality, so the fact that it works as well as it does is remarkable. However, going through $Y$ is an artifact of combining UMAP with HDBSCAN, which leads to the following question:

**Can we do better if we skip $Y$ and go straight from $V(X)$ to $\mathcal{C}$?**

Better is meant in the loosest sense and means any of cheaper, faster, cluster enough points, or more accurate. This is the question that Valerie explored and she presented her results in here talk (she also explored what happens if we also change the symmetrization of $U(X) \rightarrow V(X)$).

I won't attempt to summarize her talk or results, as that's all in her repo. Here are a couple of relevant notes:

* First, she did find examples where obtaining a clustering of $X$ going from $V(X)$ to $\mathcal{C}$ using Leiden significantly outperformed UMAP+HDBSCAN. Noteably, it was on the most complicated dataset, the Sheffield Buildings dataset.
* She ran experiments to try and quantify what graph structures UMAP was preserving or breaking that make the difference in the $V(X) \rightarrow \mathcal{C}$ step to see how to blend the resuts for a better overall algorithm high dimensional clustering algorithm.













$Y$ (or weights of $V(Y)$) and the weights of $V(X)$. Morally, we're looking for an embedding that most accurately preserves the edges weights in $Y$; that is, $w(x, y)$ in $V(X)$ is preserved as $d(V(x), V(y))$ in $Y$.