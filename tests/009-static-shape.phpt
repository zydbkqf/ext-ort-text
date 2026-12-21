--TEST--
Static session input shape is enforced at run time; dynamic dimensions may vary
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/text_static_seq.onnx')) die('skip fixture missing');
if (!file_exists(__DIR__ . '/fixtures/text_static_batch.onnx')) die('skip fixture missing');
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

// Static batch dimension: input_ids int64 [2, 128], both batch and sequence
// fixed. A batch of 1 or 3 misses the static batch size and is rejected; only
// a batch of 2 matches.
$batchSession = new Session(__DIR__ . '/fixtures/text_static_batch.onnx');
$b = new Encoder();
$b->load([
    "model" => "/tmp/b.onnx",
    "session" => $batchSession,
    "maxBatchSize" => 2,
    "inputs" => ["inputIds" => "input_ids"],
    "outputs" => ["pooledEmbedding" => "pooler_output"],
    "pooling" => "none",
]);

$rows = array_fill(0, 128, 1);

try {
    $b->encodeIds(["ids" => [$rows]]);
    echo "batch1: NO-THROW\n";
} catch (\OnnxRuntime\Text\TextException $t) {
    echo "batch1: ", explode(':', $t->getMessage())[0], "\n";
}

$two = [$rows, $rows];
$res = $b->encodeIds(["ids" => $two]);
echo "batch2: count=", $res["count"], " dimension=", $res["dimension"], "\n";

// Four rows split into two chunks of two; each chunk matches the static batch.
$four = [$rows, $rows, $rows, $rows];
$res = $b->encodeIds(["ids" => $four]);
echo "batch4: count=", $res["count"], " dimension=", $res["dimension"], "\n";

try {
    $b->encodeIds(["ids" => [$rows, $rows, $rows]]);
    echo "batch3: NO-THROW\n";
} catch (\OnnxRuntime\Text\TextException $t) {
    echo "batch3: ", explode(':', $t->getMessage())[0], "\n";
}
?>
--EXPECT--
short: MODEL_CONTRACT_MISMATCH
exact: count=1 dimension=1
batch1: MODEL_CONTRACT_MISMATCH
batch2: count=2 dimension=1
batch4: count=4 dimension=1
batch3: MODEL_CONTRACT_MISMATCH
