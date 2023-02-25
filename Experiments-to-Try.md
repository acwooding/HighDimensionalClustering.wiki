Here are my takeaways from fruitful conversations this week that stemmed from Valerie's excellent talk on her experiments with improving high dimensional clustering (slides here: https://github.com/vpoulin/HighDimensionalClustering/blob/master/reports/Clustering_High_Dimensional_Data_2.pptx results here: https://github.com/vpoulin/HighDimensionalClustering/blob/master/reports/EmpiricalStudyResults.md), and further discussions over the course of this past week.

Everything I say below is a rough approximation of what's (hopefully) morally true to make this easier to write down. Let's start with some background on what the talk was about from lens of introducing the experiments and problems to work on that I want to talk about below.

I'm going to think of UMAP+HDBSCAN as a series of algorithmic steps that go from $X \rightarrow U(X) \rightarrow V(X)  \rightarrow Y  \rightarrow C$. Let's define those steps. (I won't define everything here, see the UMAP paper https://arxiv.org/abs/1802.03426 for proper definitions). In what follows, $k$ is a fixed positive integer. Usually small-ish as it defines the size of the local neighbourhood we are considering.

1. $X \rightarrow U(X)$ Create the weighted, directed $k$-nearest neighbour graph: This step takes a set $X$ with a with a suitably defined distance $d$ (satisfying the properties of an extended pseudo-metric space) to $U(X)$, a weighted, directed, $k$-nearest neighbour graph. $U(X)$ is the union of graphs of the form

for all $x \in X$ where $\{x_1, \ldots, x_k\}$ are the nearest neighbours of $x$ and the edges weight $w_i$ is a normalization of the distance $d(x, x_i)$.
