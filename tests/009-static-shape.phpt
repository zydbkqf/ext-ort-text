--TEST--
Static session input shape is enforced at run time; dynamic dimensions may vary
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/text_static_seq.onnx')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Encoder;

// input_ids is int64 [batch, 128]: batch dynamic, sequence static at 128.
$session = new Session(__DIR__ . '/fixtures/text_static_seq.onnx');
$e = new Encoder();
$e->load([
    "model" => "/tmp/s.onnx",
    "session" => $session,
    "inputs" => ["inputIds" => "input_ids"],
    "outputs" => ["pooledEmbedding" => "pooler_output"],
    "pooling" => "none",
]);

// A short row against the static 128 sequence dimension is rejected before the
// core run; maxSequenceLength is not a substitute for this shape check.
try {
    $e->encodeIds(["ids" => [[1, 2, 3, 4]]]);
    echo "short: NO-THROW\n";
} catch (\OnnxRuntime\Text\TextException $t) {
    echo "short: ", explode(':', $t->getMessage())[0], "\n";
}

// A row matching the static dimension runs.
$ids = array_fill(0, 128, 1);
$res = $e->encodeIds(["ids" => [$ids]]);
echo "exact: count=", $res["count"], " dimension=", $res["dimension"], "\n";
?>
--EXPECT--
short: MODEL_CONTRACT_MISMATCH
exact: count=1 dimension=1
