--TEST--
Grammar: real CoLA distilbert acceptability weights decode a binary acceptable/unacceptable verdict through the tokenizer + core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
$dir = __DIR__ . '/fixtures/real-backlog/grammar_cola';
if (!file_exists($dir . '/model_quantized.onnx')) die('skip Grammar model fixture missing');
if (!file_exists($dir . '/tokenizer.json')) die('skip tokenizer fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\GrammarChecker;

$dir = __DIR__ . '/fixtures/real-backlog/grammar_cola';
// CoLA column order, confirmed against the exported weights: 0=unacceptable, 1=acceptable.
$labels = ['unacceptable', 'acceptable'];
$labelSet = array_flip($labels);

$tok = new Tokenizer();
$tok->load(['tokenizer' => $dir . '/tokenizer.json']);

$g = new GrammarChecker();
$g->load([
    'model' => $dir . '/model_quantized.onnx',
    'session' => new Session($dir . '/model_quantized.onnx'),
    'tokenizer' => $tok,
    'inputs' => ['inputIds' => 'input_ids', 'attentionMask' => 'attention_mask'],
    'outputs' => ['logits' => 'logits'],
    'id2label' => $labels,
    'activation' => 'softmax',
    'maxBatchSize' => 1,
    'padding' => ['tokenId' => 0],
]);

$texts = [
    'The cat sat on the mat.',
    'The cat on mat the sat.',
];
$run = fn(string $t) => $g->check($t)[0];

$known = true;
$finite = true;
$probability = true;
$repeatOk = true;
foreach ($texts as $t) {
    $row = $run($t);
    $repeat = $run($t);
    $top = $row['labels'][0];
    if (!isset($labelSet[$top['label']])) $known = false;
    if (!is_finite($top['score']) || $top['score'] <= 0.0 || $top['score'] > 1.0) $finite = false;
    if (!$row['isProbability']) $probability = false;
    if ($repeat['labels'][0]['label'] !== $top['label'] ||
        $repeat['labels'][0]['score'] !== $top['score']) $repeatOk = false;
    echo $t, ' => ', $top['label'], ' ', number_format($top['score'], 4, '.', ''),
        ' prob=', (int)$row['isProbability'], "\n";
}
echo 'known=', $known ? 'yes' : 'no', "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'probability=', $probability ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
The cat sat on the mat. => acceptable 0.9976 prob=1
The cat on mat the sat. => unacceptable 0.9916 prob=1
known=yes
finite=yes
probability=yes
repeatOk=yes
