"""Generate the text session contract fixtures.

These are weight-free Cast / ReduceMean / Add graphs that mirror a pooled encoder
head. They let the model load/state-machine/batch-validation PHPTs run a real
core ABI session round-trip without trained weights; the tests do not rely on a
meaningful inference result.

  - `text_contract.onnx`: two inputs, `input_ids` int64 `[batch, sequence]`,
    output `pooler_output` float `[batch, 1]`.
  - `text_multi_input.onnx`: three inputs with mixed dtypes, declared in an order
    that differs from the PHP config order: `token_type_ids` int32, `input_ids`
    int64, `attention_mask` int64. Verifies name-based slot lookup, model-order
    descriptor layout, and per-input dtype at run time.
  - `text_static_seq.onnx`: `input_ids` int64 `[batch, 128]` with a static
    sequence dimension; run-time shapes must match that static dimension.

Regenerate with:  python3 tests/fixtures/gen_text_contract.py
"""

import onnx
from onnx import TensorProto, helper


def _pooled_head(ids, inputs, name):
    cast = helper.make_node("Cast", [ids], ["cast"], to=TensorProto.FLOAT)
    mean = helper.make_node(
        "ReduceMean", ["cast"], ["pooler_output"], axes=[1], keepdims=1
    )
    output = helper.make_tensor_value_info(
        "pooler_output", TensorProto.FLOAT, [-1, 1]
    )
    graph = helper.make_graph([cast, mean], name, inputs, [output])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    return model


# 1. Two-input contract fixture (unchanged baseline).
ids = helper.make_tensor_value_info(
    "input_ids", TensorProto.INT64, [-1, -1]
)
onnx.save(_pooled_head("input_ids", [ids], "text_contract"),
          "tests/fixtures/text_contract.onnx")

# 2. Three-input mixed-dtype fixture; model order is token_type_ids,
#    input_ids, attention_mask, which differs from the config spelling order.
type_ids = helper.make_tensor_value_info(
    "token_type_ids", TensorProto.INT32, [-1, -1]
)
multi_ids = helper.make_tensor_value_info(
    "input_ids", TensorProto.INT64, [-1, -1]
)
mask = helper.make_tensor_value_info(
    "attention_mask", TensorProto.INT64, [-1, -1]
)
cast_ids = helper.make_node("Cast", ["input_ids"], ["cast_ids"], to=TensorProto.FLOAT)
cast_mask = helper.make_node("Cast", ["attention_mask"], ["cast_mask"], to=TensorProto.FLOAT)
cast_type = helper.make_node("Cast", ["token_type_ids"], ["cast_type"], to=TensorProto.FLOAT)
add_a = helper.make_node("Add", ["cast_ids", "cast_mask"], ["add_a"])
add_b = helper.make_node("Add", ["add_a", "cast_type"], ["add_b"])
mean = helper.make_node(
    "ReduceMean", ["add_b"], ["pooler_output"], axes=[1], keepdims=1
)
output = helper.make_tensor_value_info(
    "pooler_output", TensorProto.FLOAT, [-1, 1]
)
graph = helper.make_graph(
    [cast_ids, cast_mask, cast_type, add_a, add_b, mean],
    "text_multi_input", [type_ids, multi_ids, mask], [output],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
onnx.checker.check_model(model)
onnx.save(model, "tests/fixtures/text_multi_input.onnx")

# 3. Static sequence dimension: batch dynamic, sequence fixed at 128.
static_ids = helper.make_tensor_value_info(
    "input_ids", TensorProto.INT64, [-1, 128]
)
onnx.save(_pooled_head("input_ids", [static_ids], "text_static_seq"),
          "tests/fixtures/text_static_seq.onnx")

print("wrote tests/fixtures/text_contract.onnx, text_multi_input.onnx, text_static_seq.onnx")
