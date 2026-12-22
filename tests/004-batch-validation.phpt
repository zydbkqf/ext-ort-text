--TEST--
*Ids() batch: strict integer/packed/wordId/offset validation rejects malformed input
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/text_contract.onnx')) die('skip contract fixture missing');
if (!file_exists(__DIR__ . '/fixtures/text_ner.onnx')) die('skip ner fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Encoder;
use OnnxRuntime\Text\Ner;

$session = new Session(__DIR__ . '/fixtures/text_contract.onnx');
$nerSession = new Session(__DIR__ . '/fixtures/text_ner.onnx');

$e = new Encoder();
$e->load([
    "model" => "/tmp/x.onnx",
    "session" => $session,
    "inputs" => ["inputIds" => "input_ids"],
    "outputs" => ["pooledEmbedding" => "pooler_output"],
    "pooling" => "none",
]);

$cases = [
    'missing ids' => fn() => $e->encodeIds(["attentionMask" => [[1, 1]]]),
    'float id' => fn() => $e->encodeIds(["ids" => [[1, 2.5]]]),
    'numeric string' => fn() => $e->encodeIds(["ids" => [["1", "2"]]]),
    'bool id' => fn() => $e->encodeIds(["ids" => [[true, 2]]]),
    'mask not 0/1' => fn() => $e->encodeIds(["ids" => [[1, 2]], "attentionMask" => [[1, 2]]]),
    'associative row' => fn() => $e->encodeIds(["ids" => [["a" => 1, "b" => 2]]]),
];
foreach ($cases as $label => $fn) {
    try { $fn(); echo "$label: NO-THROW\n"; }
    catch (\OnnxRuntime\Text\TextException $t) { echo "$label: ", explode(':', $t->getMessage())[0], "\n"; }
}

$n = new Ner();
$n->load([
    "model" => "/tmp/n.onnx",
    "session" => $nerSession,
    "inputs" => ["inputIds" => "input_ids"],
    "outputs" => ["logits" => "logits"],
    "id2label" => ["O", "PER"],
]);

try { $n->extractEntitiesIds(["ids" => [[1, 2, 3]]]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'ner missing wordIds: ', explode(':', $t->getMessage())[0], "\n"; }

try {
    $n->extractEntitiesIds([
        "ids" => [[1, 2, 3]],
        "wordIds" => [[0, 2, -1]],
        "texts" => ["ab"],
        "offsets" => [[[0, 1], [1, 2], [0, 0]]],
    ]);
} catch (\OnnxRuntime\Text\TextException $t) { echo 'wordIds gap: ', explode(':', $t->getMessage())[0], "\n"; }

try {
    $n->extractEntitiesIds([
        "ids" => [[1, 2]],
        "wordIds" => [[0, 1]],
        "texts" => ["ab"],
        "offsets" => [[[0, 1], [1, 5]]],
    ]);
} catch (\OnnxRuntime\Text\TextException $t) { echo 'offset overflow: ', explode(':', $t->getMessage())[0], "\n"; }

try {
    $n->extractEntitiesIds([
        "ids" => [[1, 2]],
        "wordIds" => [[0, 1]],
        "texts" => ["ab"],
        "offsets" => [[[2147483648, 1], [1, 2]]],
    ]);
} catch (\OnnxRuntime\Text\TextException $t) { echo 'offset start int32 overflow: ', explode(':', $t->getMessage())[0], "\n"; }

try {
    $n->extractEntitiesIds([
        "ids" => [[1, 2]],
        "wordIds" => [[0, 1]],
        "texts" => ["ab"],
        "offsets" => [[[0, 1], [1, 2147483648]]],
    ]);
} catch (\OnnxRuntime\Text\TextException $t) { echo 'offset end int32 overflow: ', explode(':', $t->getMessage())[0], "\n"; }
?>
--EXPECT--
missing ids: INVALID_INPUT
float id: INVALID_INPUT
numeric string: INVALID_INPUT
bool id: INVALID_INPUT
mask not 0/1: INVALID_INPUT
associative row: INVALID_INPUT
ner missing wordIds: INVALID_INPUT
wordIds gap: INVALID_INPUT
offset overflow: INVALID_INPUT
offset start int32 overflow: INVALID_INPUT
offset end int32 overflow: INVALID_INPUT
