--TEST--
Mixed-dtype three-input fixture: name-based mapping, model-order layout, per-input dtype, and payload lands in the correct slot
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/text_multi_input.onnx')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Encoder;

// The model declares inputs in the order token_type_ids, input_ids,
// attention_mask; the config spells them in a different order. token_type_ids
// is int32 while input_ids / attention_mask are int64, so the run descriptors
// must carry the per-input dtype resolved from session metadata.
//
// The fixture computes mean(ids + 10*attention_mask + 100*token_type_ids).
// With ids=[1,2,3], mask=[1,1,1], typeIds=[1,1,1] the per-token values are
// 111/112/113 and the sequence mean is 112. The 100x typeIds coefficient
// makes the result depend on the segment buffer reaching the correct slot, so
// a misplaced or zeroed buffer produces a visibly different number.
$session = new Session(__DIR__ . '/fixtures/text_multi_input.onnx');
$e = new Encoder();
$e->load([
    "model" => "/tmp/m.onnx",
    "session" => $session,
    "inputs" => [
        "inputIds" => "input_ids",
        "attentionMask" => "attention_mask",
        "typeIds" => "token_type_ids",
    ],
    "outputs" => ["pooledEmbedding" => "pooler_output"],
    "pooling" => "none",
    "normalize" => false,
]);

$res = $e->encodeIds([
    "ids" => [[1, 2, 3]],
    "attentionMask" => [[1, 1, 1]],
    "typeIds" => [[1, 1, 1]],
]);

echo "count=", $res["count"], " dimension=", $res["dimension"],
    " value=", $res["vectors"][0][0], "\n";
?>
--EXPECT--
count=1 dimension=1 value=112
