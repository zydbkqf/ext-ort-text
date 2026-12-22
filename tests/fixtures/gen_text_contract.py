"""Generate the text session contract fixtures.

These are weight-free Cast / ReduceMean / Add graphs that mirror a pooled encoder
head. They let the model load/state-machine/batch-validation PHPTs run a real
core ABI session round-trip without trained weights; the tests do not rely on a
meaningful trained-model result, but the multi-input graph uses distinct per-input
weights so its output reveals whether each buffer reached its correct slot.

  - `text_contract.onnx`: two inputs, `input_ids` int64 `[batch, sequence]`,
    output `pooler_output` float `[batch, 1]`.
  - `text_multi_input.onnx`: three inputs with mixed dtypes, declared in an order
    that differs from the PHP config order: `token_type_ids` int32, `input_ids`
    int64, `attention_mask` int64. The output is the per-sequence mean of
    `input_ids + 10*attention_mask + 100*token_type_ids`, so a swapped or
    zeroed buffer changes the reported value.
  - `text_static_seq.onnx`: `input_ids` int64 `[batch, 128]` with a static
    sequence dimension; run-time sequence lengths must match it.
  - `text_static_batch.onnx`: `input_ids` int64 `[2, 128]` with a static batch
    dimension; run-time batch sizes must match it.

Task-head fixtures (single `input_ids`, head output `logits`):

  - `text_cls.onnx`: 2D `[batch, 3]` multi-class classifier head.
  - `text_cls_binary.onnx`: 2D `[batch, 1]` single-logit binary head.
  - `text_ner.onnx`: 3D `[batch, sequence, 2]` token-classification head.
  - `text_pos.onnx`: 3D `[batch, sequence, 3]` part-of-speech head.
  - `text_rerank_pair.onnx`: 2D `[batch, 2]` softmax1 reranker head.
  - `text_nli.onnx`: 2D `[batch, 3]` NLI matcher head.

The 2D head's column c holds the c-th token value; the 3D head's first column
is the token value and the other columns are its complements against fixed
constants. Column scores therefore shift with the actual input instead of
collapsing to a fixed bias order, so the decoder can exercise a different top
label / rank order rather than a constant bias ranking.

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
ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [-1, -1])
onnx.save(_pooled_head("input_ids", [ids], "text_contract"),
          "tests/fixtures/text_contract.onnx")

# 2. Three-input mixed-dtype fixture; model order is token_type_ids,
#    input_ids, attention_mask, which differs from the config spelling order.
type_ids = helper.make_tensor_value_info("token_type_ids", TensorProto.INT32, [-1, -1])
multi_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [-1, -1])
mask = helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [-1, -1])

cast_ids = helper.make_node("Cast", ["input_ids"], ["cast_ids"], to=TensorProto.FLOAT)
cast_mask = helper.make_node("Cast", ["attention_mask"], ["cast_mask"], to=TensorProto.FLOAT)
cast_type = helper.make_node("Cast", ["token_type_ids"], ["cast_type"], to=TensorProto.FLOAT)

# scale = ids + 10*mask + 100*typeIds
scale_mask = helper.make_node("Mul", ["cast_mask", "ten"], ["scale_mask"])
scale_type = helper.make_node("Mul", ["cast_type", "hundred"], ["scale_type"])
add_a = helper.make_node("Add", ["cast_ids", "scale_mask"], ["add_a"])
add_b = helper.make_node("Add", ["add_a", "scale_type"], ["add_b"])
mean = helper.make_node(
    "ReduceMean", ["add_b"], ["pooler_output"], axes=[1], keepdims=1
)
ten = helper.make_tensor("ten", TensorProto.FLOAT, [], [10.0])
hundred = helper.make_tensor("hundred", TensorProto.FLOAT, [], [100.0])
output = helper.make_tensor_value_info("pooler_output", TensorProto.FLOAT, [-1, 1])
graph = helper.make_graph(
    [cast_ids, cast_mask, cast_type, scale_mask, scale_type, add_a, add_b, mean],
    "text_multi_input", [type_ids, multi_ids, mask], [output],
    initializer=[ten, hundred],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
onnx.checker.check_model(model)
onnx.save(model, "tests/fixtures/text_multi_input.onnx")

# 3. Static sequence dimension: batch dynamic, sequence fixed at 128.
static_seq_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [-1, 128])
onnx.save(_pooled_head("input_ids", [static_seq_ids], "text_static_seq"),
          "tests/fixtures/text_static_seq.onnx")

# 4. Static batch dimension: batch fixed at 2, sequence fixed at 128.
static_batch_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [2, 128])
onnx.save(_pooled_head("input_ids", [static_batch_ids], "text_static_batch"),
          "tests/fixtures/text_static_batch.onnx")


def _head_2d(classes, name):
    ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [-1, -1])
    cast = helper.make_node("Cast", ["input_ids"], ["cast"], to=TensorProto.FLOAT)
    # Column c holds the value of the c-th token, so the argmax / rerank score
    # shifts with the actual input rather than collapsing to a fixed bias order.
    cols = []
    nodes = [cast]
    initializers = []
    for c in range(classes):
        sl = f"sl{c}"
        starts = helper.make_tensor(f"st{c}", TensorProto.INT64, [1], [c])
        ends = helper.make_tensor(f"en{c}", TensorProto.INT64, [1], [c + 1])
        axes = helper.make_tensor(f"ax{c}", TensorProto.INT64, [1], [1])
        nodes.append(helper.make_node("Slice", ["cast", f"st{c}", f"en{c}", f"ax{c}"], [sl]))
        cols.append(sl)
        initializers += [starts, ends, axes]
    logits = helper.make_node("Concat", cols, ["logits"], axis=1)
    out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [-1, classes])
    graph = helper.make_graph(nodes + [logits], name, [ids], [out],
                              initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    return model


def _head_3d(classes, name):
    ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [-1, -1])
    cast = helper.make_node("Cast", ["input_ids"], ["cast"], to=TensorProto.FLOAT)
    axes = helper.make_tensor("axes", TensorProto.INT64, [1], [2])
    unsq_node = helper.make_node("Unsqueeze", ["cast", "axes"], ["unsq"])
    # Column 0 is the token value; middle columns are the fixed complement
    # (K - value); the last column is a constant. A small token favours a
    # complement label, a large token favours column 0, so the head switches
    # label across the sequence instead of collapsing to a fixed bias order.
    complement = helper.make_tensor("complement", TensorProto.FLOAT, [1, 1, 1], [10.0])
    constant = helper.make_tensor("constant", TensorProto.FLOAT, [1, 1, 1], [5.0])
    cols = ["unsq"]
    sub_nodes = []
    for c in range(1, classes):
        sc = f"sub{c}"
        k = "complement" if c == 1 else "constant"
        sub_nodes.append(helper.make_node("Sub", [k, "unsq"], [sc]))
        cols.append(sc)
    logits = helper.make_node("Concat", cols, ["logits"], axis=2)
    out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [-1, -1, classes])
    graph = helper.make_graph([cast, unsq_node] + sub_nodes + [logits], name, [ids],
                              [out], initializer=[axes, complement, constant])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    return model


# 5. Two-dimensional task heads.
onnx.save(_head_2d(3, "text_cls"), "tests/fixtures/text_cls.onnx")
onnx.save(_head_2d(1, "text_cls_binary"), "tests/fixtures/text_cls_binary.onnx")
onnx.save(_head_2d(2, "text_rerank_pair"), "tests/fixtures/text_rerank_pair.onnx")
onnx.save(_head_2d(3, "text_nli"), "tests/fixtures/text_nli.onnx")

# 6. Three-dimensional token-classification heads.
onnx.save(_head_3d(2, "text_ner"), "tests/fixtures/text_ner.onnx")
onnx.save(_head_3d(3, "text_pos"), "tests/fixtures/text_pos.onnx")

print("wrote text_contract, text_multi_input, text_static_seq, text_static_batch")
print("wrote text_cls, text_cls_binary, text_rerank_pair, text_nli, text_ner, text_pos")
