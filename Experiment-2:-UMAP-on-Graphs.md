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

With this choice of $d$, the uniform local density assumption of UMAP translates to uniform degree, that is, assumming that every node has "local" degree $k$.

Abstracting this away from the UMAP infrastructure, the algorithm (assuming fuzzy union) in this situation looks like this:

1. Trim edges between high-degree nodes (aka. nodes with degree greater than or equal to $k$) by forcing each high-degree node to randomly select $k-1$ of its neighbours to preserve (this choice happens independently for each high-degree node). Note: each low-degree node preserves all of its neighbours.
2. Apply a force directed layout to the resulting subgraph
3. (Optionally) Apply HDBSCAN to the resulting graph embedding

**Question:** Is there an existing graph embedding/layout algorithm that does this? Basically this adds a pre-processing step before the layout step to reduce the contribution of high-degree nodes before doing the layout. If not exactly this, something similar?

It's also worth noting that by mimicking the generally low value of $k$ in UMAP, $k$ can be low enough that the default settings could often make every node a high-degree node.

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

### Example: Another toy example

Let's move on to an example where we can start to understand the impact of the choice of $k$ by dropping some edges from the complete graph. Let's pick a toy example where we have 100 nodes and the degree distribution is normal around 50(ish), big enough to see the effects of varying $k$, but small enough to still look at. This experiment is found in Notebooks 16-UMAP-on-graphs-2.ipynb. (This example is randomly generated, so the mean is slightly different every time I run it). This example is mainly here to make sure that I'm using and writing code correctly before moving on to benchmark datasets.

<img src="images/100_hc_deg_distribution.png">

To try and understand what $k$ is doing, I'd like to see what varying $k$ does with respect to how $X \rightarrow V(X)$ preserves cliques. In other words, how does it treat the embedded $n$-complete graphs.

The following table displays the percentage of $n$-cliques preserved at different $k$ values (clique size is along the top, $k$ is along the side). We start with $n=2$ to also display how edges are preserved.

<table border="1" class="dataframe"> <thead>    <tr style="text-align: right;">      <th></th>      <th>2</th>      <th>3</th>      <th>4</th>      <th>5</th>      <th>6</th>      <th>7</th>      <th>8</th>      <th>9</th>    </tr>  </thead>  <tbody>    <tr>      <th>3</th>      <td>11</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>    </tr>    <tr>      <th>8</th>      <td>28</td>      <td>2</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>    </tr>    <tr>      <th>13</th>      <td>44</td>      <td>8</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>    </tr>    <tr>      <th>18</th>      <td>58</td>      <td>18</td>      <td>3</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>    </tr>    <tr>      <th>23</th>      <td>70</td>      <td>34</td>      <td>10</td>      <td>2</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>    </tr>    <tr>      <th>28</th>      <td>80</td>      <td>50</td>      <td>24</td>      <td>8</td>      <td>2</td>      <td>0</td>      <td>0</td>      <td>0</td>    </tr>    <tr>      <th>33</th>      <td>87</td>      <td>65</td>      <td>41</td>      <td>21</td>      <td>8</td>      <td>2</td>      <td>0</td>      <td>0</td>    </tr>    <tr>      <th>38</th>      <td>93</td>      <td>81</td>      <td>64</td>      <td>45</td>      <td>28</td>      <td>15</td>      <td>7</td>      <td>2</td>    </tr>    <tr>      <th>43</th>      <td>97</td>      <td>92</td>      <td>84</td>      <td>73</td>      <td>60</td>      <td>45</td>      <td>28</td>      <td>9</td>    </tr>    <tr>      <th>48</th>      <td>99</td>      <td>98</td>      <td>97</td>      <td>94</td>      <td>91</td>      <td>87</td>      <td>82</td>      <td>70</td>    </tr>    <tr>      <th>53</th>      <td>100</td>      <td>100</td>      <td>100</td>      <td>100</td>      <td>100</td>      <td>100</td>      <td>100</td>      <td>100</td>    </tr>  </tbody></table>


To make sense of this, we compare it with randomly removing the same number of edges from a graph as at every $k$ value and call this graph $R(X)$.

Here's the results for preserving cliques when randomly removing the same number of edges:

<table border="1" class="dataframe">  <thead>    <tr style="text-align: right;">      <th></th>      <th>2</th>      <th>3</th>      <th>4</th>      <th>5</th>      <th>6</th>      <th>7</th>      <th>8</th>      <th>9</th>    </tr>  </thead>  <tbody>    <tr>      <th>3</th>      <td>11</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>    </tr>    <tr>      <th>8</th>      <td>28</td>      <td>2</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>    </tr>    <tr>      <th>13</th>      <td>44</td>      <td>8</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>    </tr>    <tr>      <th>18</th>      <td>58</td>      <td>19</td>      <td>3</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>    </tr>    <tr>      <th>23</th>      <td>70</td>      <td>35</td>      <td>12</td>      <td>3</td>      <td>0</td>      <td>0</td>      <td>0</td>      <td>0</td>    </tr>    <tr>      <th>28</th>      <td>80</td>      <td>51</td>      <td>26</td>      <td>10</td>      <td>3</td>      <td>0</td>      <td>0</td>      <td>0</td>    </tr>    <tr>      <th>33</th>      <td>87</td>      <td>66</td>      <td>43</td>      <td>24</td>      <td>11</td>      <td>4</td>      <td>1</td>      <td>1</td>    </tr>    <tr>      <th>38</th>      <td>93</td>      <td>82</td>      <td>68</td>      <td>52</td>      <td>38</td>      <td>26</td>      <td>17</td>      <td>9</td>    </tr>    <tr>      <th>43</th>      <td>97</td>      <td>93</td>      <td>87</td>      <td>79</td>      <td>70</td>      <td>62</td>      <td>55</td>      <td>52</td>    </tr>    <tr>      <th>48</th>      <td>99</td>      <td>98</td>      <td>97</td>      <td>95</td>      <td>93</td>      <td>91</td>      <td>88</td>      <td>83</td>    </tr>    <tr>      <th>53</th>      <td>100</td>      <td>100</td>      <td>100</td>      <td>100</td>      <td>100</td>      <td>100</td>      <td>100</td>      <td>100</td>    </tr>  </tbody></table>

At first glance, it looks like there are more cliques preserved in the random removal of edges than in the UMAP version, especially with the larger cliques. (Note that by construction, the number of 2-cliques are identical between them).

And here are the corresponding plots:
<img src="images/100_hc_cliques.png">

<img src="images/100_hc_cliques_rx.png">

And here's the mean and variance on the degrees for varying choices of $k$:

$R(X)$

    3:, mean: 5.8, variance:4.14
    8:, mean: 14.78, variance:10.671599999999998
    13:, mean: 22.82, variance:11.427599999999998
    18:, mean: 29.86, variance:17.820399999999996
    23:, mean: 35.98, variance:24.2596
    28:, mean: 40.98, variance:22.599599999999995
    33:, mean: 44.66, variance:23.104400000000005
    38:, mean: 47.9, variance:22.109999999999996
    43:, mean: 49.86, variance:24.100399999999993
    48:, mean: 50.84, variance:22.534399999999994


$V(X)$

    3:, mean: 5.8, variance:2.68
    8:, mean: 14.78, variance:5.4916
    13:, mean: 22.82, variance:8.927600000000002
    18:, mean: 29.86, variance:9.260399999999999
    23:, mean: 35.98, variance:11.179599999999995
    28:, mean: 40.98, variance:11.399599999999998
    33:, mean: 44.66, variance:13.404399999999999
    38:, mean: 47.9, variance:14.39
    43:, mean: 49.86, variance:17.3204
    48:, mean: 50.84, variance:21.654399999999995

Note that the same mean degree for $R(X)$ and $V(X)$ confirms that we removed the correct number of edges each time.

While this is only an anecdotal comparison, it's enough to start to get a sense of some of what's going on. Something interesting happens with the degree distribution, in particular, the UMAP case keeps the variance of the degree distribution lower than random removal of edges. This sounds obvious in retrospect as UMAP is trying to give every node  of $V(X)$ a fuzzy degree $k$, and is consistent with the idea that in this case, uniform local density translates to uniform degree. In other words, I haven't botched the code too badly anwhere as the results are consistent with what I'd expect from the math.

Time to do something more closer to the real world.

## Example: American College Football Dataset