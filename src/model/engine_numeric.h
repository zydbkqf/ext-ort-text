/*
 * Numeric half of the model heads: activation, sequence pooling, L2
 * normalisation and cosine similarity.  Pure C++, no ORT / Zend dependency so
 * the rules stay unit-testable, mirroring the RN PoolingEngine.
 */

#ifndef ORTT_ENGINE_NUMERIC_H
#define ORTT_ENGINE_NUMERIC_H

#include <cstddef>
#include <vector>

#include "model/backend_contract.h"

namespace ortt {

/* Elementwise activation over one row of logits. */
std::vector<float> activate(const float *logits, size_t count, Activation kind);

/* Sentence pooling over `[batch, sequence, dimension]`; `mask` excludes
 * padding for mean / max.  `kind` must not be None here. */
std::vector<float> poolSequences(const float *hidden, size_t batchSize,
                                 size_t sequenceLength, size_t dimension,
                                 const uint8_t *mask, Pooling kind);

/* L2 normalise in place; a zero vector stays zeros instead of becoming NaN. */
void normalizeL2(float *values, size_t dimension);

/* Cosine similarity of two equally sized vectors; 0 when either side is zero. */
float cosineSimilarity(const float *a, const float *b, size_t dimension);

}  // namespace ortt

#endif  // ORTT_ENGINE_NUMERIC_H
