--TEST--
NLI: real deberta-v3-small cross-encoder judges reference/answer pairs in both directions through the pair tokenizer + core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!rm_assets_present('nli_deberta')) die('skip NLI model fixture missing');
?>
--FILE--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\SemanticMatcher;

$assets = rm_verify('nli_deberta');
$cfg = json_decode(file_get_contents($assets['config']), true);
$labels = array_values($cfg['id2label']);
$verdicts = ['equivalent', 'partial', 'contradiction', 'unrelated'];

$tok = new Tokenizer();
$tok->load(['tokenizer' => $assets['tokenizer']]);

$m = new SemanticMatcher();
$m->load([
    'model' => $assets['model'],
    'session' => new Session($assets['model']),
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
    if (!rm_probability($res['score'])) $finite = false;
    foreach ($res['perReference'] as $pr) {
        if (!is_finite($pr['entailment']) || !is_finite($pr['contradiction'])) $finite = false;
    }
}
$repeatOk = json_encode($run($cases['entailment-ish'])) === json_encode($results['entailment-ish']);

// Bidirectional inference sends a reference's forward/backward rows in one
// batch, so the matcher cannot run under a declared single-row batch.
$batchOneRejected = false;
try {
    (new SemanticMatcher())->load([
        'model' => $assets['model'],
        'session' => new Session($assets['model']),
        'tokenizer' => $tok,
        'references' => ['The cat sat on the mat.'],
        'inputs' => ['inputIds' => 'input_ids', 'attentionMask' => 'attention_mask'],
        'outputs' => ['logits' => 'logits'],
        'id2label' => $labels,
        'maxBatchSize' => 1,
        'padding' => ['tokenId' => 0],
    ]);
} catch (\OnnxRuntime\Text\TextException $x) {
    $batchOneRejected = explode(':', $x->getMessage())[0] === 'CONFIG_INVALID';
}

$ent = $results['entailment-ish']['perReference'][0];
$con = $results['contradiction-ish']['perReference'][0];
$entWins = $ent['entailment'] > $ent['contradiction'];
$contWins = $con['contradiction'] > $con['entailment'];

echo 'labels=', count($labels), "\n";
foreach ($results as $name => $res) {
    echo "$name label={$res['label']} best=" . ($res['bestReferenceIndex'] ?? '-') . "\n";
}
echo 'entWins=', $entWins ? 'yes' : 'no', "\n";
echo 'contWins=', $contWins ? 'yes' : 'no', "\n";
echo 'known=', $known ? 'yes' : 'no', "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
echo 'batchOneRejected=', $batchOneRejected ? 'yes' : 'no', "\n";
?>
--EXPECT--
labels=3
entailment-ish label=equivalent best=0
contradiction-ish label=contradiction best=0
entWins=yes
contWins=yes
known=yes
finite=yes
repeatOk=yes
batchOneRejected=yes
