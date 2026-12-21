/*
 * Weighted, undirected PageRank shared by sentence TextRank and the keyword
 * graph.  Uniform teleport, 30 iterations, damping 0.85 (frozen to match the
 * RN rankGraph).  Returns raw unnormalised ranks; callers normalise against
 * their own best.
 */

#ifndef ORTT_GRAPH_RANK_H
#define ORTT_GRAPH_RANK_H

#include <cstddef>
#include <unordered_map>
#include <vector>

namespace ortt {

using WeightedAdjacency = std::vector<std::unordered_map<size_t, double>>;

std::vector<double> rankGraph(size_t n, const WeightedAdjacency &edges);

}  // namespace ortt

#endif  // ORTT_GRAPH_RANK_H
