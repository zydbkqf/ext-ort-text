--TEST--
Reranker: real ms-marco MiniLM cross-encoder scores query/document pairs through the pair tokenizer + core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!rm_assets_present('rerank_msmarco')) die('skip reranker model fixture missing');
?>
--FILE--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\Reranker;

$assets = rm_verify('rerank_msmarco');

$tok = new Tokenizer();
$tok->load(['tokenizer' => $assets['tokenizer']]);

$rer = new Reranker();
$rer->load([
    'model' => $assets['model'],
    'session' => new Session($assets['model']),
    'tokenizer' => $tok,
    'inputs' => ['inputIds' => 'input_ids', 'attentionMask' => 'attention_mask', 'typeIds' => 'token_type_ids'],
    'outputs' => ['logits' => 'logits'],
    'scoreMode' => 'logit',
    'maxBatchSize' => 3,
    'padding' => ['tokenId' => 0],
]);

$query = 'What is the capital of France?';
$docs = [
    'Paris is the capital of France.',
    'A recipe for chocolate cake with butter and sugar.',
    'The Eiffel Tower stands on the Seine in Paris.',
];
$run = fn() => $rer->rerank($query, $docs);
$rows = $run();
$repeat = $run();

$finite = true;
$isLogit = true;
$indices = [];
foreach ($rows as $r) {
    $indices[] = $r['index'];
    if (!is_finite($r['score'])) $finite = false;
    if ($r['isProbability']) $isLogit = false;
}
sort($indices);
$coversAll = $indices === [0, 1, 2];
$repeatOk = json_encode($repeat) === json_encode($rows);
// The direct answer ranks above the unrelated recipe; scores are non-increasing.
$topIsAnswer = $rows[0]['index'] === 0;
$lastIsUnrelated = $rows[count($rows) - 1]['index'] === 1;
$monotonic = true;
for ($i = 1; $i < count($rows); $i++) {
    if ($rows[$i - 1]['score'] < $rows[$i]['score']) $monotonic = false;
}

echo 'count=', count($rows), "\n";
echo 'order=' . implode(',', array_map(fn($r) => $r['index'], $rows)) . "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'logit=', $isLogit ? 'yes' : 'no', "\n";
echo 'coversAll=', $coversAll ? 'yes' : 'no', "\n";
echo 'topIsAnswer=', $topIsAnswer ? 'yes' : 'no', "\n";
echo 'lastIsUnrelated=', $lastIsUnrelated ? 'yes' : 'no', "\n";
echo 'monotonic=', $monotonic ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
count=3
order=0,2,1
finite=yes
logit=yes
coversAll=yes
topIsAnswer=yes
lastIsUnrelated=yes
monotonic=yes
repeatOk=yes
