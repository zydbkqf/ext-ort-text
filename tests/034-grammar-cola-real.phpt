--TEST--
Grammar: real CoLA distilbert acceptability weights decode a binary acceptable/unacceptable verdict through the tokenizer + core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!rm_assets_present('grammar_cola')) die('skip Grammar model fixture missing');
?>
--FILE--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\GrammarChecker;

$assets = rm_verify('grammar_cola');
// Column order confirmed against the exported weights and recorded in the
// manifest notes: 0 = unacceptable, 1 = acceptable.
$labels = ['unacceptable', 'acceptable'];
$labelSet = array_flip($labels);

$tok = new Tokenizer();
$tok->load(['tokenizer' => $assets['tokenizer']]);

$g = new GrammarChecker();
$g->load([
    'model' => $assets['model'],
    'session' => new Session($assets['model']),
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
$confident = true;
$repeatOk = true;
foreach ($texts as $t) {
    $row = $run($t);
    $repeat = $run($t);
    $top = $row['labels'][0];
    if (!isset($labelSet[$top['label']])) $known = false;
    if (!rm_probability($top['score'])) $finite = false;
    if ($top['score'] <= 0.5) $confident = false;
    if (!$row['isProbability']) $probability = false;
    if ($repeat['labels'][0]['label'] !== $top['label'] ||
        $repeat['labels'][0]['score'] !== $top['score']) $repeatOk = false;
    echo $t, ' => ', $top['label'], ' prob=', (int)$row['isProbability'], "\n";
}
echo 'known=', $known ? 'yes' : 'no', "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'probability=', $probability ? 'yes' : 'no', "\n";
echo 'confident=', $confident ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
The cat sat on the mat. => acceptable prob=1
The cat on mat the sat. => unacceptable prob=1
known=yes
finite=yes
probability=yes
confident=yes
repeatOk=yes
