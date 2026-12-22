--TEST--
Classifier: real distilbert SST-2 sentiment weights decode two-class softmax through the tokenizer + core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
$dir = __DIR__ . '/fixtures/real-backlog/cls_sst2';
if (!file_exists($dir . '/model_quantized.onnx')) die('skip classifier model fixture missing');
if (!file_exists($dir . '/config.json')) die('skip classifier label config missing');
if (!file_exists($dir . '/tokenizer.json')) die('skip tokenizer fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\Classifier;

$dir = __DIR__ . '/fixtures/real-backlog/cls_sst2';
$cfg = json_decode(file_get_contents($dir . '/config.json'), true);
$labels = array_values($cfg['id2label']);
$labelSet = array_flip($labels);

$tok = new Tokenizer();
$tok->load(['tokenizer' => $dir . '/tokenizer.json']);

$cls = new Classifier();
$cls->load([
    'model' => $dir . '/model_quantized.onnx',
    'session' => new Session($dir . '/model_quantized.onnx'),
    'tokenizer' => $tok,
    'inputs' => ['inputIds' => 'input_ids', 'attentionMask' => 'attention_mask'],
    'outputs' => ['logits' => 'logits'],
    'id2label' => $labels,
    'activation' => 'softmax',
    'maxBatchSize' => 2,
    'padding' => ['tokenId' => 0],
]);

$texts = [
    'This movie was absolutely wonderful and I loved every minute of it.',
    'Terrible waste of time, boring and disappointing from start to finish.',
];
$run = fn() => $cls->classify($texts, ['all' => true]);
$rows = $run();
$repeat = $run();

$known = true;
$finite = true;
$probability = true;
foreach ($rows as $row) {
    if (!$row['isProbability']) $probability = false;
    foreach ($row['labels'] as $l) {
        if (!isset($labelSet[$l['label']])) $known = false;
        if (!is_finite($l['score']) || $l['score'] < 0.0 || $l['score'] > 1.0) $finite = false;
    }
}
$repeatOk = json_encode($repeat) === json_encode($rows);

echo 'labels=', count($labels), "\n";
foreach ($rows as $i => $row) {
    $top = $row['labels'][0];
    echo "row=$i top={$top['label']} score=" . number_format($top['score'], 4, '.', '')
        . " prob=" . (int)$row['isProbability'] . " n=" . count($row['labels']) . "\n";
}
echo 'known=', $known ? 'yes' : 'no', "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'probability=', $probability ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
labels=2
row=0 top=POSITIVE score=0.9999 prob=1 n=2
row=1 top=NEGATIVE score=0.9998 prob=1 n=2
known=yes
finite=yes
probability=yes
repeatOk=yes
