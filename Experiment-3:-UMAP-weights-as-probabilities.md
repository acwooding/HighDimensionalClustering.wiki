## Clustering on the UMAP graph using weights as probabilities

We are trying out some ways to use the idea that the weights of the edges on the UMAP graph can be thought of as the probability that the edge exists. 

### Consensus Clustering
The first idea is to build a bunch of unweighted graphs that are sampled from the weights off of the UMAP graph (as in, an edge exists in the unweighted graphs according to its weight). Then cluster these graphs and take the consensus between them to get a probability that two nodes are in the same cluster and consider that the new weight of the edges (similar to how ECG works). Then cluster the final graph. Some initial results are here: https://github.com/vpoulin/HighDimensionalClustering/blob/concensus/notebooks/19-Concensus_Clustering_Random_graphs.ipynb and there is definitely work to be done to figure out how to do this well (there are a lot of choices) and why it doesn't work in some cases. 

### Hierarchical Clustering
The idea here is to do a form of divisive hierarchical clustering, by dropping edges from lowest weights to highest weights (least probably to most probable edges) and taking clusters to be the persistent connected components. This is inspired by HDBSCAN with the notion of connected components as as proxy for density.

The first explorations were done by generating all of the flat cuts. The flat cuts seem to highlight some of the immediate complications of thinking of the UMAP weights as probabilities, especially in the case of the weight 1 edges. These will hold together components to the very end that should otherwise break apart. We know that in all cases outside of COIL in the main datasets being explored that there is a significant issue with there being weight 1 external edges in the UMAP graph (see https://github.com/vpoulin/HighDimensionalClustering/blob/master/reports/EmpiricalStudyResults.md#discriminant-properties). This suggests that for any approach that uses the weights as "probabilities", need a better way to "glue together" the normalized neighbourhoods from the directed UMAP graph that re-globalizes the construction (one of the benefits of the UMAP layout is that it re-introduces a global notion of geometry that doesn't seem to be captured yet in the UMAP graph).

Furthermore, flat cuts look ok in some cases, and look like they really won't work well in other cases. This is no surprise. As with any hierarchical clustering algorithm, it's hard to decide how to define the cuts. 

These initial explorations also show that the flat cuts with the highest modularity don't always lead to the best ARI and AMI scores. This is gives another view on how clustering algorithms that maximize modularity don't seem to quite capture what we want and need here on the UMAP graph.