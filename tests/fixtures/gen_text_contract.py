"""Generate the text session contract fixture.

`text_contract.onnx` is a weight-free Cast + ReduceMean graph that mirrors a
pooled encoder head: input `input_ids` int64 `[batch, sequence]`, output
`pooler_output` float `[batch, 1]`. It lets the model load/state-machine and
batch-validation PHPTs run a real core ABI session round-trip without trained
weights.  The fixture only has to resolve and match the declared input names;
these tests do not rely on a meaningful inference result.

Regenerate with:  python3 tests/fixtures/gen_text_contract.py
"""

import onnx
from onnx import TensorProto, helper

ids = helper.make_tensor_value_info(
    "input_ids", TensorProto.INT64, [-1, -1]
)
pooled = helper.make_tensor_value_info(
    "pooler_output", TensorProto.FLOAT, [-1, 1]
)

cast = helper.make_node("Cast", ["input_ids"], ["cast"], to=TensorProto.FLOAT)
mean = helper.make_node(
    "ReduceMean", ["cast"], ["pooler_output"], axes=[1], keepdims=1
)

graph = helper.make_graph([cast, mean], "text_contract", [ids], [pooled])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
onnx.checker.check_model(model)
onnx.save(model, "tests/fixtures/text_contract.onnx")
print("wrote tests/fixtures/text_contract.onnx")
