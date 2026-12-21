/*
 * Runtime asset path resolution and byte reading for the dictionary/rule
 * objects.  The PHP extension has no app bundle: the only supported base is
 * `absolute` (an explicit filesystem path).  Relative paths, bundle/asset
 * bases and automatic directory lookup are rejected at parse time instead of
 * failing inside a stream.  Reads are size-capped; an oversized file throws
 * MEMORY_LIMIT_EXCEEDED rather than allocating by the file's own size.
 */

#ifndef ORTT_ASSET_PATH_H
#define ORTT_ASSET_PATH_H

#include <string>

#include "php.h"

namespace ortt {

struct ModelPath {
    std::string path;
    std::string base = "absolute";
};

/*
 * Parse a config entry that may be a bare path string or a `{path, base}` map.
 * A bare string is treated as `absolute`.  Unsupported bases throw
 * CONFIG_INVALID.
 */
ModelPath parseModelPath(zval *zv, const char *field);

/* Read every byte behind an already-resolved absolute path.  An unreadable or
 * missing file throws ASSET_NOT_FOUND; an empty file is left to the engine. */
std::string readAssetBytes(const ModelPath &mp, const char *what);

}  // namespace ortt

#endif  // ORTT_ASSET_PATH_H
