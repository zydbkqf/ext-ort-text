--TEST--
NLI: real deberta-v3-small cross-encoder judges reference/answer pairs in both directions through the pair tokenizer + core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
$dir = __DIR__ . '/fixtures/real-backlog/nli_deberta';
if (!file_exists($dir . '/model_quantized.onnx')) die('skip NLI model fixture missing');
if (!file_exists($dir . '/config.json')) die('skip NLI label config missing');
if (!file_exists($dir . '/tokenizer.json')) die('skip tokenizer fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\SemanticMatcher;

$dir = __DIR__ . '/fixtures/real-backlog/nli_deberta';
$cfg = json_decode(file_get_contents($dir . '/config.json'), true);
$labels = array_values($cfg['id2label']);
$verdicts = ['equivalent', 'partial', 'contradiction', 'unrelated'];

$tok = new Tokenizer();
$tok->load(['tokenizer' => $dir . '/tokenizer.json']);

$m = new SemanticMatcher();
$m->load([
    'model' => $dir . '/model_quantized.onnx',
    'session' => new Session($dir . '/model_quantized.onnx'),
    'tokenizer' => $tok,
    'references' => ['The cat sat on the mat.'],
    'inputs' => ['inputIds' => 'input_ids', 'attentionMask' => 'attention_mask'],
    'outputs' => ['logits' => 'logits'],
    'id2label' => $labels,
    'maxBatchSize' => 2,
    'padding' => ['tokenId' => 0],
]);

$cases = [
    'entailment-ish' => 'A feline was resting on the mat.',
    'contradiction-ish' => 'A dog ran outside in the rain.',
];
$run = fn($answer) => $m->match($answer);

$finite = true;
$known = true;
$results = [];
foreach ($cases as $name => $answer) {
    $results[$name] = $run($answer);
}
foreach ($results as $name => $res) {
    if (!in_array($res['label'], $verdicts, true)) $known = false;
    if (!is_finite($res['score']) || $res['score'] < 0.0 || $res['score'] > 1.0) $finite = false;
    foreach ($res['perReference'] as $pr) {
        if (!is_finite($pr['entailment']) || !is_finite($pr['contradiction'])) $finite = false;
    }
}
$repeatOk = json_encode($run($cases['entailment-ish'])) === json_encode($results['entailment-ish']);

echo 'labels=', count($labels), "\n";
foreach ($results as $name => $res) {
    echo "$name label={$res['label']} score=" . number_format($res['score'], 4, '.', '')
        . " best=" . ($res['bestReferenceIndex'] ?? '-') . "\n";
    foreach ($res['perReference'] as $pr) {
        echo "   ref={$pr['index']} ent=" . number_format($pr['entailment'], 4, '.', '')
            . " cont=" . number_format($pr['contradiction'], 4, '.', '') . "\n";
    }
}
echo 'known=', $known ? 'yes' : 'no', "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
labels=3
entailment-ish label=equivalent score=0.8430 best=0
   ref=0 ent=0.8430 cont=0.0013
contradiction-ish label=contradiction score=0.0000 best=0
   ref=0 ent=0.0000 cont=1.0000
known=yes
finite=yes
repeatOk=yes
