#ifndef PHP_ORT_TEXT_H
#define PHP_ORT_TEXT_H

#include <memory>

#include "php.h"
#include "model/model_base.h"

#define PHP_ORT_TEXT_EXTNAME "ort_text"
#define PHP_ORT_TEXT_VERSION "0.1.0"

extern zend_module_entry ort_text_module_entry;
#define phpext_ort_text_ptr &ort_text_module_entry

namespace ortt {
namespace zend {

struct ModelObject {
    ModelBackend *backend;
    zend_object std;
};

struct RuleObject {
    ModelBackend *backend;
    zend_object std;
};

}  // namespace zend
}  // namespace ortt

#endif  // PHP_ORT_TEXT_H
