--TEST--
Binding input guards: non-string text, unloaded matcher references, mismatched texts row count
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/text_ner.onnx')) die('skip ner fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\KeywordExtractor;use OnnxRuntime\Text\Summarizer;
use OnnxRuntime\Text\SemanticMatcher;
use OnnxRuntime\Text\Ner;

// H2: extract rejects a non-string text.
$kw = new KeywordExtractor();
$kw->load([]);
try { $kw->extract(123); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'kw text type: ', explode(':', $t->getMessage())[0], "\n"; }

// H3: summarize rejects a non-string text.
$sm = new Summarizer();
$sm->load([]);
try { $sm->summarize(123); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'sm text type: ', explode(':', $t->getMessage())[0], "\n"; }

// H1: setReferences on an unloaded matcher rejects instead of null-deref.
$m = new SemanticMatcher();
try { $m->setReferences(["a"]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'matcher not loaded: ', explode(':', $t->getMessage())[0], "\n"; }

// H4: texts row count must match ids.
$nerSession = new Session(__DIR__ . '/fixtures/text_ner.onnx');
$n = new Ner();
$n->load([
    "model" => "/tmp/n.onnx",
    "session" => $nerSession,
    "inputs" => ["inputIds" => "input_ids"],
    "outputs" => ["logits" => "logits"],
    "id2label" => ["O", "PER"],
]);
try {
    $n->extractEntitiesIds([
        "ids" => [[1, 2], [3, 4]],
        "wordIds" => [[0, 1], [0, 1]],
        "texts" => ["ab"],
        "offsets" => [[[0, 1], [1, 2]], [[0, 1], [1, 2]]],
    ]);
} catch (\OnnxRuntime\Text\TextException $t) { echo 'texts row count: ', explode(':', $t->getMessage())[0], "\n"; }

// H2: a non-NLI session-supplied model rejects an expectedDigest here.
$n2 = new Ner();
try {
    $n2->load([
        "model" => "/tmp/n.onnx",
        "session" => $nerSession,
        "expectedDigest" => str_repeat('0', 64),
        "inputs" => ["inputIds" => "input_ids"],
        "outputs" => ["logits" => "logits"],
        "id2label" => ["O", "PER"],
    ]);
    echo 'ner digest: accepted', "\n";
} catch (\OnnxRuntime\Text\TextException $t) { echo 'ner digest: ', explode(':', $t->getMessage())[0], "\n"; }
?>
--EXPECT--
kw text type: INVALID_INPUT
sm text type: INVALID_INPUT
matcher not loaded: NOT_LOADED
texts row count: INVALID_INPUT
ner digest: CONFIG_INVALID
