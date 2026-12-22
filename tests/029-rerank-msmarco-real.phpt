--TEST--
Reranker: real ms-marco MiniLM cross-encoder scores query/document pairs through the pair tokenizer + core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
$dir = __DIR__ . '/fixtures/real-backlog/rerank_msmarco';
if (!file_exists($dir . '/model_quantized.onnx')) die('skip reranker model fixture missing');
if (!file_exists($dir . '/tokenizer.json')) die('skip tokenizer fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\Reranker;

$dir = __DIR__ . '/fixtures/real-backlog/rerank_msmarco';

$tok = new Tokenizer();
$tok->load(['tokenizer' => $dir . '/tokenizer.json']);

$rer = new Reranker();
$rer->load([
    'model' => $dir . '/model_quantized.onnx',
    'session' => new Session($dir . '/model_quantized.onnx'),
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
$indices = [];
foreach ($rows as $r) {
    $indices[] = $r['index'];
    if (!is_finite($r['score'])) $finite = false;
}
sort($indices);
$coversAll = $indices === [0, 1, 2];
$repeatOk = json_encode($repeat) === json_encode($rows);
// The direct answer ranks above the unrelated recipe.
$topIsAnswer = $rows[0]['index'] === 0;
$lastIsUnrelated = $rows[count($rows) - 1]['index'] === 1;

echo 'count=', count($rows), "\n";
foreach ($rows as $r) {
    echo "idx={$r['index']} score=" . number_format($r['score'], 4, '.', '') . " prob=" . (int)$r['isProbability'] . "\n";
}
echo 'order=' . implode(',', array_map(fn($r) => $r['index'], $rows)) . "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'coversAll=', $coversAll ? 'yes' : 'no', "\n";
echo 'topIsAnswer=', $topIsAnswer ? 'yes' : 'no', "\n";
echo 'lastIsUnrelated=', $lastIsUnrelated ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
count=3
idx=0 score=8.3805 prob=0
idx=2 score=-5.7513 prob=0
idx=1 score=-11.1468 prob=0
order=0,2,1
finite=yes
coversAll=yes
topIsAnswer=yes
lastIsUnrelated=yes
repeatOk=yes
