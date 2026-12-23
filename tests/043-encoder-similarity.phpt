--TEST--
Encoder: similarity runs two rows in one batch and returns their cosine; batch-one models are rejected
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/text_contract.onnx')) die('skip contract fixture missing');
if (!file_exists(__DIR__ . '/fixtures/tiny_bpe_tokenizer.json')) die('skip tokenizer fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Encoder;
use OnnxRuntime\Text\Tokenizer;

$session = new Session(__DIR__ . '/fixtures/text_contract.onnx');
$tokenizer = new Tokenizer();
$tokenizer->load(["tokenizer" => __DIR__ . '/fixtures/tiny_bpe_tokenizer.json']);

// A model that accepts only one row cannot run the two-row similarity batch.
$one = new Encoder();
$one->load([
    "model" => "/tmp/x.onnx",
    "session" => $session,
    "tokenizer" => $tokenizer,
    "inputs" => ["inputIds" => "input_ids"],
    "outputs" => ["pooledEmbedding" => "pooler_output"],
    "pooling" => "none",
    "padding" => ["tokenId" => 0],
]);
try {
    $one->similarity("hello", "hello");
    echo "batch-one: NO-THROW\n";
} catch (\OnnxRuntime\Text\TextException $t) {
    echo "batch-one: ", explode(':', $t->getMessage())[0], "\n";
}

$two = new Encoder();
$two->load([
    "model" => "/tmp/x.onnx",
    "session" => $session,
    "tokenizer" => $tokenizer,
    "maxBatchSize" => 2,
    "inputs" => ["inputIds" => "input_ids"],
    "outputs" => ["pooledEmbedding" => "pooler_output"],
    "pooling" => "none",
    "padding" => ["tokenId" => 0],
]);

$same = $two->similarity("hello world", "hello world");
$diff = $two->similarity("hello world", "goodbye moon");
echo "same finite=", is_finite($same) ? 'yes' : 'no', " value=", round($same, 4), "\n";
echo "diff finite=", is_finite($diff) ? 'yes' : 'no', " value=", round($diff, 4), "\n";

try {
    $two->similarity(123, "hello");
    echo "non-string: NO-THROW\n";
} catch (\OnnxRuntime\Text\TextException $t) {
    echo "non-string: ", explode(':', $t->getMessage())[0], "\n";
}
?>
--EXPECT--
batch-one: CONFIG_INVALID
same finite=yes value=1
diff finite=yes value=1
non-string: INVALID_INPUT
