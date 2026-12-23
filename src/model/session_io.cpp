#include "model/session_io.h"

namespace ortt {

int findOutputIndex(const CoreRunResult &result, const std::string &want) {
    if (want.empty()) return -1;
    for (size_t i = 0; i < result.outputNames.size(); ++i) {
        if (result.outputNames[i] == want) return static_cast<int>(i);
    }
    return -1;
}

}  // namespace ortt
