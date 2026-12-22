--TEST--
Classifier: real distilbert SST-2 sentiment weights decode two-class softmax through the tokenizer + core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!rm_assets_present('cls_sst2')) die('skip classifier model fixture missing');
?>
--FILE--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\Classifier;

$assets = rm_verify('cls_sst2');
$cfg = json_decode(file_get_contents($assets['config']), true);
$labels = array_values($cfg['id2label']);
$labelSet = array_flip($labels);

$tok = new Tokenizer();
$tok->load(['tokenizer' => $assets['tokenizer']]);

$cls = new Classifier();
$cls->load([
    'model' => $assets['model'],
    'session' => new Session($assets['model']),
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
$confident = true;
foreach ($rows as $row) {
    if (!$row['isProbability']) $probability = false;
    $top = $row['labels'][0];
    if (!isset($labelSet[$top['label']])) $known = false;
    if (!rm_probability($top['score'])) $finite = false;
    if ($top['score'] <= 0.5) $confident = false;
    foreach ($row['labels'] as $l) {
        if (!rm_probability($l['score'])) $finite = false;
    }
}
$repeatOk = json_encode($repeat) === json_encode($rows);

echo 'labels=', count($labels), "\n";
foreach ($rows as $i => $row) {
    $top = $row['labels'][0];
    echo "row=$i top={$top['label']} prob=" . (int)$row['isProbability'] . " n=" . count($row['labels']) . "\n";
}
echo 'known=', $known ? 'yes' : 'no', "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'probability=', $probability ? 'yes' : 'no', "\n";
echo 'confident=', $confident ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
labels=2
row=0 top=POSITIVE prob=1 n=2
row=1 top=NEGATIVE prob=1 n=2
known=yes
finite=yes
probability=yes
confident=yes
repeatOk=yes
