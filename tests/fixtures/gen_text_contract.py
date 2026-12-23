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

The 2D head computes `logit_c = mean(ids) * w_c + b_c`, so it stays valid for
any sequence length and the ranking shifts with the row mean instead of a fixed
bias order. The 3D head's first column is the token value and the other columns
are its complements against fixed constants, so the tag switches across the
sequence.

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


def _head_2d(classes, name, weights, biases):
    ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [-1, -1])
    cast = helper.make_node("Cast", ["input_ids"], ["cast"], to=TensorProto.FLOAT)
    # logit_c = mean(ids) * w_c + b_c.  The row mean keeps the head independent of
    # the sequence length (a single-token row is valid), while per-class slopes
    # and biases make the ranking shift with the actual input instead of a fixed
    # bias order.
    mean = helper.make_node("ReduceMean", ["cast"], ["mean"], axes=[1], keepdims=1)
    w = helper.make_tensor("w", TensorProto.FLOAT, [1, classes],
                           [float(x) for x in weights])
    b = helper.make_tensor("b", TensorProto.FLOAT, [1, classes],
                           [float(x) for x in biases])
    mul = helper.make_node("Mul", ["mean", "w"], ["scaled"])
    add = helper.make_node("Add", ["scaled", "b"], ["logits"])
    out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [-1, classes])
    graph = helper.make_graph([cast, mean, mul, add], name, [ids], [out],
                              initializer=[w, b])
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


# 5. Two-dimensional task heads.  Per-class slopes/biases: a low mean favours a
#    complement column, a high mean favours the slope-positive column.
onnx.save(_head_2d(3, "text_cls", [1, -1, 0], [0, 4, 2]), "tests/fixtures/text_cls.onnx")
onnx.save(_head_2d(1, "text_cls_binary", [1], [0]), "tests/fixtures/text_cls_binary.onnx")
onnx.save(_head_2d(2, "text_rerank_pair", [1, -1], [0, 2]), "tests/fixtures/text_rerank_pair.onnx")
onnx.save(_head_2d(3, "text_nli", [1, -1, 0], [0, 4, 2]), "tests/fixtures/text_nli.onnx")

# 6. Three-dimensional token-classification heads.
onnx.save(_head_3d(2, "text_ner"), "tests/fixtures/text_ner.onnx")
onnx.save(_head_3d(3, "text_pos"), "tests/fixtures/text_pos.onnx")

# 7. Rewriter encoder-decoder synthetic graphs. Weight-free round-trip fixtures:
#    the encoder tiles the ids along a fixed hidden width, the decoder emits a
#    constant logits row whose eos column (id 1) wins on the first step, so
#    decode stops immediately. These fixtures only verify name-based slot and
#    output binding; they do not cover multi-step greedy decoding. The swapped-
#    input graphs declare their slots in the opposite order to exercise
#    name-based slot resolution; the swapped-output decoder puts an auxiliary
#    tensor ahead of `logits` to exercise name-based output binding. Hidden
#    width H and vocab V are kept small.
RW_H = 4
RW_V = 4


def _rw_encoder(swap_inputs, name):
    ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, -1])
    mask = helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [1, -1])
    cast = helper.make_node("Cast", ["input_ids"], ["cast"], to=TensorProto.FLOAT)
    axes = helper.make_tensor("axes", TensorProto.INT64, [1], [2])
    unsq = helper.make_node("Unsqueeze", ["cast", "axes"], ["unsq"])
    repeats = helper.make_tensor("repeats", TensorProto.INT64, [3], [1, 1, RW_H])
    tile = helper.make_node("Tile", ["unsq", "repeats"], ["encoder_hidden_states"])
    out = helper.make_tensor_value_info("encoder_hidden_states", TensorProto.FLOAT,
                                       [1, -1, RW_H])
    inputs = [mask, ids] if swap_inputs else [ids, mask]
    graph = helper.make_graph([cast, unsq, tile], name, inputs, [out],
                              initializer=[axes, repeats])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    return model


def _rw_decoder(row, swap_inputs, swap_outputs, name):
    width = len(row)
    dec = helper.make_tensor_value_info("decoder_input_ids", TensorProto.INT64, [1, -1])
    hid = helper.make_tensor_value_info("encoder_hidden_states", TensorProto.FLOAT,
                                       [1, -1, RW_H])
    logits_t = helper.make_tensor("logits_t", TensorProto.FLOAT, [1, 1, width], row)
    logits_node = helper.make_node("Constant", [], ["logits"], value=logits_t)
    logits_out = helper.make_tensor_value_info("logits", TensorProto.FLOAT,
                                               [1, -1, width])
    inputs = [hid, dec] if swap_inputs else [dec, hid]
    nodes = [logits_node]
    outputs = [logits_out]
    if swap_outputs:
        aux_t = helper.make_tensor("aux_t", TensorProto.FLOAT, [1, 1, 1], [7.0])
        aux_node = helper.make_node("Constant", [], ["aux"], value=aux_t)
        aux_out = helper.make_tensor_value_info("aux", TensorProto.FLOAT, [1, 1, 1])
        nodes = [aux_node, logits_node]
        outputs = [aux_out, logits_out]
    graph = helper.make_graph(nodes, name, inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    return model


EOS_ROW = [0.0, 10.0, 0.0, 0.0]          # eos id 1 wins, stops on step one
NON_EOS_ROW = [0.0, 0.0, 10.0, 0.0]       # id 2 wins, runs to the token budget
NAN_ROW = [float("nan"), 0.0, 0.0, 0.0]  # non-finite logit must be rejected
SHORT_ROW = [0.0, 10.0, 0.0]              # width 3 != declared vocab 4

onnx.save(_rw_encoder(False, "rw_enc"), "tests/fixtures/rw_encoder.onnx")
onnx.save(_rw_encoder(True, "rw_enc_swap"), "tests/fixtures/rw_encoder_swap_inputs.onnx")
onnx.save(_rw_decoder(EOS_ROW, False, False, "rw_dec"), "tests/fixtures/rw_decoder.onnx")
onnx.save(_rw_decoder(EOS_ROW, True, False, "rw_dec_swap_in"),
          "tests/fixtures/rw_decoder_swap_inputs.onnx")
onnx.save(_rw_decoder(EOS_ROW, False, True, "rw_dec_swap_out"),
          "tests/fixtures/rw_decoder_swap_outputs.onnx")
onnx.save(_rw_decoder(NON_EOS_ROW, False, False, "rw_dec_non_eos"),
          "tests/fixtures/rw_decoder_non_eos.onnx")
onnx.save(_rw_decoder(NAN_ROW, False, False, "rw_dec_nan"),
          "tests/fixtures/rw_decoder_nan.onnx")
onnx.save(_rw_decoder(SHORT_ROW, False, False, "rw_dec_short"),
          "tests/fixtures/rw_decoder_wrong_width.onnx")

print("wrote text_contract, text_multi_input, text_static_seq, text_static_batch")
print("wrote text_cls, text_cls_binary, text_rerank_pair, text_nli, text_ner, text_pos")
print("wrote rw_encoder, rw_encoder_swap_inputs, rw_decoder, rw_decoder_swap_inputs, "
      "rw_decoder_swap_outputs, rw_decoder_non_eos, rw_decoder_nan, "
      "rw_decoder_wrong_width")
