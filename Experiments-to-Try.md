Here are my takeaways from fruitful conversations this week that stemmed from Valerie's talk on her experiments with improving high dimensional clustering (slides here: https://github.com/vpoulin/HighDimensionalClustering/blob/master/reports/Clustering_High_Dimensional_Data_2.pptx results here: https://github.com/vpoulin/HighDimensionalClustering/blob/master/reports/EmpiricalStudyResults.md), and further discussions over the course of this past week. I'd been hoping to think about this for a while, and I finally had the chance to spend a couple of days loading these problems into my head, so I'd like to write it down while it's fresh.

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

Side Note: I have a question about this step. Why do the cross-entropy calculation against $V(Y)$ instead of against $Y$ directly? What changes? What breaks?

This is the end of the UMAP steps.

### Step 4: $Y \rightarrow \mathcal{C}$
Cluster $Y$ using HDBSCAN: This is a hierarchical density based method for clustering that is well described here: https://hdbscan.readthedocs.io/en/latest/how_hdbscan_works.html . I won't attempt to explain it here, but I'll make a couple of notes that will be relevant later. HDBSCAN is a true clustering algorithm in that it is **not** a partioning. It will happily refuse to cluster uncluserable points. Two, the implementation of HDBSCAN also uses an $\ell$-nearest neighbour graph to create $\mathcal{C}$.

## The Motivating Question

In Leland's talk here: https://math.sci.uwo.ca/~jardine/TDA-2022-recordings/McInnes-01.mp4 and initial experiments here: https://gist.github.com/lmcinnes/24ed5c22c80125be5133811d677eae7b , he poses some questions about clustering high dimensional data that stem from the observation that UMAP+HDBSCAN seems to perform quite well as a high dimensional clustering algorithm. High dimensional clustering is hard and fraught with peril because of the curse of dimensionality, so the fact that it works as well as it does is remarkable. However, going through $Y$ is an artifact of combining UMAP with HDBSCAN, which leads to the following question:

**Can we do better if we skip $Y$ and go straight from $V(X)$ to $\mathcal{C}$?**

Better is meant in the loosest sense and means any of cheaper, faster, cluster enough points, or more accurate. This is the question that Valerie explored and she presented her results in her talk (she also explored what happens if we also change the symmetrization of $U(X) \rightarrow V(X)$).

I won't attempt to summarize her talk or results, as that's all in her repo. Here are a couple of relevant notes:

* First, she did find examples where obtaining a clustering of $X$ going from $V(X)$ to $\mathcal{C}$ using Leiden significantly outperformed UMAP+HDBSCAN. Noteably, it was on the most complicated dataset where this difference was most pronounced (the Sheffield Buildings dataset).
* She ran experiments to try and quantify what graph structures UMAP was preserving or breaking that make the difference in the $V(X) \rightarrow \mathcal{C}$ step to see how to blend the resuts for a better overall algorithm high dimensional clustering algorithm.

## Takeaways
After trying to cram as much conversation around the problems inpired by this motivating question into my head as possible over the past few days, here are my takeaways, phrased as experiments or ideas I'd like to try out and collaborate on (or hope that someone else will work on and I can learn about from them!).

### Experiment #1: Try HDBSCAN directly on $V(X)$

The idea here is to try to replicate the results of standard UMAP+HDBSCAN by skipping $Y$ without modifying anything else. Even if it's too slow to be truly useful, it would be a good baseline to have the moral equivalent of $V(X) \rightarrow Y \rightarrow \mathcal{C}$ without passing through $Y$. With the right choice of distance/density on $V(X)$, this should be able to help discern when and how $Y$ is destroying or introducing information that affects the $\mathcal{C}$. At this stage, the goal here isn't to improve on what's happening but to be able to pick the appropriate distance directly on $V(X)$ to closely match what UMAP+HDBSCAN is already doing.

My initial hypothesis for how to empirically test the "right" choice for how to compute distance/density on $V(X)$ to use HDBSCAN directly on $V(X)$ would be that for datasets $X$ that embed nicely in $Y$ as the in-between step, the clustering obtained by passing through $Y$ will be basically the same as not passing through $Y$. In cases where $X$ fits badly into $Y$ (like $Y$ has too low of dimension or $X$ doesn't fit nicely on a manifold), then I'd expect this to show up by changing the clusters in a noticeable way.

From conversations, it seems like a reasonable theoretically motivated place to start to attempt this would be by defining the distance on $V(X)$ to be the minimum path length (up to $k$-hops or maybe even less). Path length sounds initially a bit scary from a computational perspective, but because of the way $V(X)$ encodes information primarily about the $k$-nearest neighbours, a reasonable approximation to this would likely be good enough.

This approach has the benefit of skipping the rather expensive graph layout step and potentially reusing the $k$-nearest neighbour graph as input to HDBSCAN, and so there is some room for the distance computation to be somewhat expensive and still be reasonable vs. standard UMAP+HDBSCAN. Admittedly re-using the $k$-nn graph would force the same $k$ to be used for HDBSCAN as in UMAP (for better or for worse?!)

This is a relatively easy experiment to run, since HDBSCAN as is can be handed a precomputed distance matrix and would give some nice baseline information supposing a good choice of distance on $V(X)$ can be determined.

### Experiment #2: Evaluate UMAP(+HDBSCAN) as a graph embedding(clustering) algorithm

In trying to think of examples that would be easy to reason about where going from $V(X) \rightarrow \mathcal{C}$ directly instead of going through $Y$, I started thinking about UMAP as a graph embedding algorithm. That is, let $X$ be a graph with an extended pseudo-metric on it. Then directly out of the box, UMAP is a graph embedding algorithm. Choosing $X$ to be a graph seemed like an obvious way to generate examples of $X$ where passing through $Y$ could easily break a lot of important information that you would want to encode in its clusters.

It's worth noting, that $X$ could also be a hypergraph with an extended pseudo-metric on it, so UMAP(+HDBSCAN) is also a hypergraph embedding(clustering) algorithm.

This is interesting since it is an obvious application that stretches UMAP outside of the notion of manifold learning, but where it's topological foundations still apply in ways that can be simply reasoned with. This makes sense in the same way that Algebraic Geometry is an extension of Differential Geometry where you give up the manifold structure and maintain the algebraic formalism. Graphs seem like the starter candidate to play with in exploring what happens when you pick a nice topological object (with lots of distances to choose from) that doesn't have any intrinsic relationship with Euclidean space.

Aside from trying to find minimal examples to highlight what "breaks" if you go through $Y$, I'm generally interested in how to adapt this approach to the world of graphs, since this gives a graph and hypergraph clustering algorithm that isn't a partitioning, and can be adapted many ways depending on the choice of distance that is selected. I'm interested in how these approaches be leveraged on social network type graphs/hypergraphs.

I've heard that distances based on random walk or commute distance calculations have been tried in the past to do this. I didn't get a chance to corner any of the folks who would know in detail what's been done in this area before, but to the best of my knowledge a thorough evaluation of UMAP+HDBSCAN as a graph embedding/clustering algorithm hasn't been done. I intend to do more digging on this.

At the same time, we've already thought about $V(X) \rightarrow Y \rightarrow \mathcal{C}$ as a weighted graph embedding algorithm (by forgetting about the previous steps and applying the graph layout and clustering steps). I'm also curious how this trucated part of this algorithm fares if $V(X)$ is replaced by $X$ where $X$ is a weighted graph.

Now to formulate the experiments here. There are many choices of families of graphs $X$ and distances to choose from. I'd like to start with choices that are easy to compute or where the idea of a local neighbourhood makes sense and to try and understand how the choice of distance impacts what local structures are being preserved. Here are some distances to try:

* The distance matrix is the adjacency matrix. This is (should be) a degenerate example. The adjacency matrix gives a binary notion of distance that preserves single step neighbours only. Technically to be an ep metric, the distances should be 1 (or the weight) if we're neighbours, 0 to myself, and $\infty$ if we're not. Otherwise it breaks the triangle inequality. (I'm also curious what happens if I just put the adjacency matrix in as the distance matrix even though it breaks the triangle inequality. Does it encode anything or completely break?)
* $n$-hop distance for different small $n$
* Other standard path-based distances
* Personalized page rank (PPR): This was suggested as it has a nice flavour of a capturing a local point of view that likely contains information that one would want to preserve for link prediction tasks. This is also likely to encode local community structure in ways that may translate to preserving modularity upon clustering.
* Triangle counts: A way of potentially preserving local connectivity information which again, might help with encoding community information to help with clustering communities.

As for datasets to try (in escalating levels of difficulty):

* Toy graphs to try and interpret what's happening
* Small-ish random graphs with certain properties
* ABCD benchmarks with noise and outliers
* Other standard benchmarking datasets for various applications depending on the choice of distance (community detection, link prediction, neighbourhood stability)

It would be good to do some baseline benchmarking as a graph embedding and clustering algorithm to see if any of the distance choices seem to be worth pursuing further. In theory, there ought to be an appropriate distance for whatever local property we want to preserve in the embedding and in the clustering depending on the task. I'm sure there's existing work with some of these combinations, so I'm hoping to find out what I can about what's already been done here.

### Experiment #3: Vary how to get from $V(X)$ to $\mathcal{C}$ as a graph clustering algorithm

This combines Valerie's existing work, Experiment #1 and Experiment #2. It's a way at trying to better understand what information gets lost when going through $Y$. Furthermore, $X \rightarrow V(X) \rightarrow \mathcal{C}$ on a graph now becomes an algorithm purely based on topological information in the sense that we've now dropped all reference Euclidean space. The hope is that by this point we will be able to better articulate what's going on from $V(X)$ to $\mathcal{C}$ without reference to $Y$.

### Experiment #4: Stability results for UMAP on graphs
XXX FOrmerly #7

### Experiment #5: Augmenting other graph clustering algorithms with UMAP based ideas

A particuarly interesting example amongst the combinations listed in Experiment #2 and #3 is using $X$ with PPR and using Louvain for the $V(X) \rightarrow \mathcal{C}$ step. There was an idea to take that even further. That is, replace the $X \rightarrow V(X)$ step, but borrow the idea of giving $X$ weights based on the structures you want to preserve as input to a graph clustering algorithm. So for example, taking $X$ with PPR to define the weights on the graph and then run Louvain.

### Experiment #5: Varying $k$

Now we start to get into the ideas that start to change how the $X \rightarrow U(X) \rightarrow V(X)$ steps work in general. There was an idea to vary $k$ based on local graph information. This could be done (by motivation from how ECG work) by iterative steps to refine $U(X)$. In particular, there's no formal reason for $k$ to be fixed other than the problem of deciding how to pick $k$ for each $x$ seems expensive and subject to the curse of dimensionality which is what we're trying to find a solution to.

### Experiment #6: Use a combination of balls and neighbours to create $U(X)$

This seems like the most tractable version of Experiment #5.

### Experiment #7: Change the symmetrization/glueing function from $U(X) \rightarrow V(X)$

The last slide of this talk by Rick explains in theory how to do it: https://www.uwo.ca/math/faculty/jardine/lectures/UMAP-work-math.pdf

I haven't wrapped my mind around how one would implement this and what it means for the weights (i.e. how to compute this from the adjacency matrix $A$).

### Other experiments and things to think about