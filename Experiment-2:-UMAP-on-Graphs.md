### Experiment #2: Evaluate UMAP(+HDBSCAN) as a graph embedding(clustering) algorithm

This is a description of my work on Experiment #2 from [[Experiments to Try]], and notation is defined there.

In this experiment, I'm interested in UMAP as a graph embedding (clustering) algortihm. That is, let $X$ be a graph with an extended pseudo-metric $d$ on it. Then directly out of the box, UMAP(+HDBSCAN) is a graph embedding (clustering) algorithm. For each choice of $d$ we get a different graph embedding (clustering) algorithm.

The goal of this experiment is **not** to figure out what UMAP(+HDBSCAN) **should** do as a graph algorithm, but to quantify what it already does do and establish baselines before messing with anything. Any attempts to improve the algorithm in the graph setting should then be expected to outperform these baselines. Since there are no mathematical obstructions to using UMAP on graphs, it will be interesting to see how closely the code aligns with the math. I don't expect this to be perfect, since UMAP was designed and optimized for dimension reduction on vector spaces, and not on a discrete object like a graph. I'm hoping to pick some examples that will help us see the gaps between what it was designed to do and what it can do, and eventually, help to determine what it *should* do, both on graphs and in the context of learning from it to improve high dimensional clustering.

Because of the simplicity of these examples, I don't expect any of this to be new to the experts, but it's a way for me to build intuition, find gotchas that would impact results down the line, and share with others who are starting out on thinking about this since I don't see these examples written down already.

## Adjacency as Similarity on Simple Graphs
In my initial foray into this, I'm picking the simplest examples I can think of. So first off, let $X$ be a simple graph. Define the distance/similarity on the graph by adjacency. That is: $d(x, y) = 1$ if $x$ is adjacent to $y$, $d(x, x) = 0$ and $d(x, y) = \infty$ otherwise. Intuition suggests this is a reasonable thing to do, since the basic building block of a graph is to say that $x$ and $y$ are related (aka. similar) if there is an edge connecting them. In this way, we are communicating to UMAP to consider two nodes similar if they are adjacent.

Mathematically (as far as I understand at the moment), I'd expect the steps $X \rightarrow U(X) \rightarrow V(X)$ to work as follows with a fixed parameter `n_neighbours = k`.

1. $\bf{X \rightarrow U(X)}$: For a node $x$, if $x$ has degree less than $k$, then $x$ has an outgoing edge to each of its neighbours in $U(X)$. If $x$ has degree $k$ or higher, then we pick $k-1$ of its neighbours (by definition in UMAP, $x$ is considered its own nearest neighbour), and $x$ has an outgoing edge to each of these $k-1$ neighbours in $U(X)$. There is no canonical way to break ties between neighbours, so for now, assume that the choice of of the $k-1$ subset of neighbours aside from myself is random.
1. **$\bf{U(X) \rightarrow V(X)}$:** We'll highlight the two possible extremes here. If we combine edges via fuzzy union, then we are dropping the direction on edges, that is, there is an edge between $x$ and $y$ if $x \rightarrow y$ or $y \rightarrow x$. If we combine edges via fuzzy intersection, then we only keep bidirectional edges, that is, there is an edge between $x$ and $y$ if $x \rightarrow y$ and $y \rightarrow x$.

In short, $V(X)$ is a subgraph of $X$ with same nodes, and where the parameter $k$ mediates which edges of $X$ are kept in $V(X)$. In this way, the parameter $k$ acts like a threshold that treats nodes with degree at least $k$ differently that nodes with degree less than $k$, that is, nodes with degree $k$ and more can be considered *high degree nodes*. From what I understand, it is not unusual with graph algorithms to treat high degree nodes differently than lower degree nodes, lest the high degree nodes dominate the result of an embedding/clustering.

### Example: $n$-complete graph
Let's check what happens when we try to apply this to an $n$-complete graph in code. Topologically, this represents the 1-skeleton of an $n$-simplex, making it a natural starting place from the point of view of the theoretical backing for UMAP.

Note: In all of the following examples we'll be following the `metric='precomputed'` code path by handing UMAP a precomputed distance matrix, as that is the easiest way to play these games at the moment, and this choice does impact how UMAP behaves in some ways.

More details and the supporting computations for these observations are in Notebook 15-UMAP-on-graphs-1-complete-graph.ipynb.

#### Out-of-the-box
First up, let $n=20$ and $k=10$, and let's try UMAP straight out of the box so to speak. Something strange seems to be happening right away.

Here's $V(X)$ with fuzzy union:
<img src="images/20_complete_fuzzy_union_ootb.png">

Here's $V(X)$ with fuzzy intersection:
<img src="images/20_complete_fuzzy_intersection_ootb.png">

After closer inspecting, we see that UMAP is determining the $k-1$ nearest neighbours by calling a sorting algorithm, which basically sorts the rows using quicksort, and picks the same neighbours for almost all of the nodes. This is definitely not what we want.

To get a sense of how degenerate this form of tie-break is, let's set $n=2000$, $k=10$ and check out the embedding that we get (with fuzzy union):
<img src="images/2000_complete_embedding_ootb.png">

The takeaway here is that when dealing with situations where a tie-break is required to choose the $k$-nearest neighbours (which happens often with discrete metrics and rarely with continuous metrics), `metric="precomputed"` doesn't work in a reasonable way at the moment. This will have to be worked around.

#### Randomly breaking ties for nearest neighbours
Let's try modifying the distance matrix to "fake" randomly choosing the nearest neighbours.

Here's the embedding $Y$ (with fuzzy union):
<img src="images/2000_complete_embedding_random.png">

At this point, basically everything seems to work as one would expect from the math description given [above](#adjacency-as-similarity-on-simple-graphs). (Checking this can be seen in the notebook). The number of edges in $V(X)$ (depending on the choice of fuzzy intersection or union) is consistent with what we'd expect from an $n$ choose $k$ type argument and whether we keep all edges or only bidirectional edges when we simplify the graph. I'll admit that I was pleasantly surprised that this was as easy as it was to do. In short, we can move on to the next step.

I won't display the results of fuzzy intersection, because this pretty much breaks the layout algorithm in all cases. The layout step $V(X) \rightarrow Y$ doesn't lay out disconnected points, and since $V(X)$ is mostly singletons after the fuzzy intersection step, there are hardly any points left. In particular, by randomly choosing 9 neighbours from 2000 possibilities to create $U(X)$, there are very few bidirectional edges (roughly 86), so almost all of the points are singletons, and the embedding consists of laying out the connected pairs of points.

In the case of an $n$-complete graph, since the distance from every point to every other point is the same, fuzzy union will basically say that all points are equally similar, and fuzzy intersection will basically say that all points are equally dissimilar. The way that the layout step works can't handle the "everything is dissimilar" case. From now on, we'll simply assume that we're using fuzzy union since fuzzy intersection is not going to preserve enough information to be useful in this setting.

#### Other possibilities for breaking ties for nearest neighbours
Here are a couple of other options for how to break ties for the nearest neighbours:

* Another option is to keep all of the neighbours from the tie. In the case of an $n$-simplex, $X \rightarrow V(X)$ will always be the identity. This likely adds too much computational complexity in the extreme cases (like this one) and keeps too much information as we're not doing anything to select only local information. This is probably reasonable and fine in cases with very few ties, but unreasonable when there are highly connected objects like an $n$-simplex in the data (where $k$ is smaller than $n$).
* Another option is to leave out all of the neighbours that are tied. In the case of an $n$-simplex, then $V(X)$ is a completely disconnected graph on $n$-nodes. This retains no connection information from a highly connected object, so is also likely not what we want in cases where there are a lot of ties for $k^{th}$ nearest neighbour. Since UMAP depends on having at least a first neighbour, this could completely break in other ways as well (which I haven't tested out). As with the previous case, this is likely ok and maybe even what we want when there are very few ties, but will be problematic when there exist a lot of ties.

Every other option is something between these two extremes. Randomly filling out the $k$ neighbours from the tied choices seems like a reasonable solution to this and doesn't add computational complexity to latter stages of the algorithm since everything has the right number of neighbours. Furthermore, this seems to give a nice and reasonable result on the $n$-simplex.

### Example: Highly connected graph

Let's move on to an example where we can start to understand the impact of the choice of $k$. Let's pick a toy example where we have 100 nodes and the degree distribution is normal around 70(ish), big enough to see the effects of varying $k$, but small enough to still look at. This experiment is found in Notebooks 16-UMAP-on-graphs-2.ipynb. (This example is randomly generated, so the mean is slightly different every time I run it).


XXX Insert the degree distribution

To try and understand what $k$ is doing, I'd like to see what varying $k$ does with respect to how $X \rightarrow V(X)$ preserves cliques. In other words, how does it treat the embedded $n$-complete graphs.