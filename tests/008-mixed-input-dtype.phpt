--TEST--
Mixed-dtype three-input fixture: name-based mapping, model-order layout, per-input dtype at run time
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
]);

$res = $e->encodeIds([
    "ids" => [[1, 2, 3]],
    "attentionMask" => [[1, 1, 1]],
]);
echo "count=", $res["count"], " dimension=", $res["dimension"], "\n";
?>
--EXPECT--
count=1 dimension=1
