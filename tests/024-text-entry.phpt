--TEST--
Text entry: inject a loaded Tokenizer, encode texts through the adapter and run the encoder head
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/text_contract.onnx')) die('skip contract fixture missing');
if (!file_exists(__DIR__ . '/fixtures/text_nli.onnx')) die('skip nli fixture missing');
if (!file_exists(__DIR__ . '/fixtures/tiny_bpe_tokenizer.json')) die('skip tokenizer fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Encoder;
use OnnxRuntime\Text\Tokenizer;

$session = new Session(__DIR__ . '/fixtures/text_contract.onnx');

// A model loaded without a tokenizer exposes only its *Ids() entry.
$bare = new Encoder();
$bare->load([
    "model" => "/tmp/x.onnx",
    "session" => $session,
    "inputs" => ["inputIds" => "input_ids"],
    "outputs" => ["pooledEmbedding" => "pooler_output"],
    "pooling" => "none",
]);
try {
    $bare->encode(["hello world"]);
    echo "bare encode: NO-THROW\n";
} catch (\OnnxRuntime\Text\TextException $t) {
    echo "bare encode: ", explode(':', $t->getMessage())[0], "\n";
}

$tokenizer = new Tokenizer();
$tokenizer->load(["tokenizer" => __DIR__ . '/fixtures/tiny_bpe_tokenizer.json']);

$encoder = new Encoder();
$encoder->load([
    "model" => "/tmp/x.onnx",
    "session" => $session,
    "tokenizer" => $tokenizer,
    "inputs" => ["inputIds" => "input_ids"],
    "outputs" => ["pooledEmbedding" => "pooler_output"],
    "pooling" => "none",
    "padding" => ["tokenId" => 0],
]);

$res = $encoder->encode(["hello world"]);
echo "count=", $res["count"], " dimension=", $res["dimension"], "\n";

try {
    $encoder->encode([]);
    echo "empty texts: NO-THROW\n";
} catch (\OnnxRuntime\Text\TextException $t) {
    echo "empty texts: ", explode(':', $t->getMessage())[0], "\n";
}

try {
    $encoder->encode([123]);
    echo "non-string: NO-THROW\n";
} catch (\OnnxRuntime\Text\TextException $t) {
    echo "non-string: ", explode(':', $t->getMessage())[0], "\n";
}

// options.kind must be query|passage; anything else is a config error.
try {
    $encoder->encode(["hello"], ["kind" => "bogus"]);
    echo "bad kind: NO-THROW\n";
} catch (\OnnxRuntime\Text\TextException $t) {
    echo "bad kind: ", explode(':', $t->getMessage())[0], "\n";
}

// Reranker: empty documents short-circuit to an empty ranked list (no Session run).
$pairSession = new Session(__DIR__ . '/fixtures/text_multi_input.onnx');
$nliSession = new Session(__DIR__ . '/fixtures/text_nli.onnx');
$reranker = new \OnnxRuntime\Text\Reranker();
$reranker->load([
    "model" => "/tmp/x.onnx",
    "session" => $pairSession,
    "tokenizer" => $tokenizer,
    "inputs" => ["inputIds" => "input_ids", "attentionMask" => "attention_mask", "typeIds" => "token_type_ids"],
    "outputs" => ["logits" => "pooler_output"],
    "scoreMode" => "logit",
]);
$emptyDocs = $reranker->rerank("query", []);
echo "empty docs: ", count($emptyDocs), "\n";

// Matcher: references are rejected at load time when empty or blank.
$loadCases = [
    "load empty" => [],
    "load blank" => ["", "  "],
    "load missing" => null,
];
foreach ($loadCases as $label => $refs) {
    try {
        $m = new \OnnxRuntime\Text\SemanticMatcher();
        $cfg = [
            "model" => "/tmp/x.onnx",
            "session" => $nliSession,
            "tokenizer" => $tokenizer,
            "id2label" => ["entailment", "neutral", "contradiction"],
            "inputs" => ["inputIds" => "input_ids"],
            "outputs" => ["logits" => "logits"],
            "maxBatchSize" => 2,
        ];
        if ($refs !== null) {
            $cfg["references"] = $refs;
        }
        $m->load($cfg);
        echo $label, ": NO-THROW\n";
    } catch (\OnnxRuntime\Text\TextException $t) {
        echo $label, ": ", explode(':', $t->getMessage())[0], "\n";
    }
}

// Matcher: references may be replaced after load; empty/blank are rejected.
$matcher = new \OnnxRuntime\Text\SemanticMatcher();
$matcher->load([
    "model" => "/tmp/x.onnx",
    "session" => $nliSession,
    "tokenizer" => $tokenizer,
    "references" => ["initial reference"],
    "id2label" => ["entailment", "neutral", "contradiction"],
    "inputs" => ["inputIds" => "input_ids"],
    "outputs" => ["logits" => "logits"],
    "maxBatchSize" => 2,
]);
try {
    $matcher->setReferences([]);
    echo "set empty: NO-THROW\n";
} catch (\OnnxRuntime\Text\TextException $t) {
    echo "set empty: ", explode(':', $t->getMessage())[0], "\n";
}
$matcher->setReferences(["reference A", "reference B"]);
echo "set valid: OK\n";
?>
--EXPECT--
bare encode: NOT_LOADED
count=1 dimension=1
empty texts: INVALID_INPUT
non-string: INVALID_INPUT
bad kind: CONFIG_INVALID
empty docs: 0
load empty: CONFIG_INVALID
load blank: CONFIG_INVALID
load missing: CONFIG_INVALID
set empty: CONFIG_INVALID
set valid: OK
