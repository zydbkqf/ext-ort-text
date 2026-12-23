--TEST--
NLI: real deberta-v3-small multi-reference aggregation keeps per-reference order and bestReferenceIndex aligned (local fixture, SKIP if absent)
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

// Three references in a fixed order: a related sentence, a contradictory one,
// and an unrelated one. The answer matches the first reference. The matcher
// builds a forward + backward pair per reference (3 refs = 6 pairs), which
// maxBatchSize 6 has to hold.
$refs = [
    'The cat sat on the mat.',
    'A dog ran outside in the rain.',
    'The capital of France is Paris.',
];

$m = new SemanticMatcher();
$m->load([
    'model' => $assets['model'],
    'session' => new Session($assets['model']),
    'tokenizer' => $tok,
    'references' => $refs,
    'inputs' => ['inputIds' => 'input_ids', 'attentionMask' => 'attention_mask'],
    'outputs' => ['logits' => 'logits'],
    'id2label' => $labels,
    'maxBatchSize' => 6,
    'padding' => ['tokenId' => 0],
]);

$answer = 'A feline was resting on the mat.';
$run = fn() => $m->match($answer);
$res = $run();
$repeat = $run();

$known = in_array($res['label'], $verdicts, true);
$finite = rm_probability($res['score']);
$order = array_map(fn($pr) => $pr['index'], $res['perReference']);
$orderAligned = $order === [0, 1, 2];
// Indices must be unique and cover [0, 1, 2] exactly.
$coverage = count(array_unique($order)) === 3 && $orderAligned;

$byIndex = [];
foreach ($res['perReference'] as $pr) {
    $byIndex[$pr['index']] = $pr;
    $finite = $finite && is_finite($pr['entailment']) && is_finite($pr['contradiction']);
}
$best = $res['bestReferenceIndex'];
$bestIsTop = isset($byIndex[$best]);
$bestEntIsMax = false;
$ref0EntWins = false;
$ref1ContWins = false;
$ref2ContWins = false;
if ($bestIsTop) {
    // Winner's entailment must be the highest, matching the aggregation rule.
    $bestEntIsMax = true;
    foreach ($byIndex as $pr) {
        if ($byIndex[$best]['entailment'] < $pr['entailment']) {
            $bestEntIsMax = false;
        }
    }
}
if (isset($byIndex[0])) {
    $ref0EntWins = $byIndex[0]['entailment'] > $byIndex[0]['contradiction'];
}
if (isset($byIndex[1])) {
    $ref1ContWins = $byIndex[1]['contradiction'] > $byIndex[1]['entailment'];
}
if (isset($byIndex[2])) {
    $ref2ContWins = $byIndex[2]['contradiction'] > $byIndex[2]['entailment'];
}
$repeatOk = json_encode($repeat) === json_encode($res);

$algorithmOk = ($res['algorithm'] ?? null) === 'match-v1';
$policyOk = ($res['truncationPolicy'] ?? null) === 'truncate-answer';
$prov = $res['provenance'] ?? [];
$provOk = ($prov['catalogId'] ?? null) === '' &&
          ($prov['catalogEntryDigest'] ?? null) === '' &&
          ($prov['catalogEntryDigestVersion'] ?? null) === 0 &&
          strlen($prov['nliArtifactDigest'] ?? '') === 64 &&
          strlen($prov['tokenizerDigest'] ?? '') === 64;
$truncOk = isset($res['truncation']['answer'], $res['truncation']['reference']);
$perTruncOk = true;
foreach ($res['perReference'] as $pr) {
    if (!isset($pr['truncation']['answer'], $pr['truncation']['reference'])) $perTruncOk = false;
}

echo 'labels=', count($labels), "\n";
echo 'refs=', count($res['perReference']), "\n";
echo 'best=', $best, "\n";
echo 'order=', implode(',', $order), "\n";
echo 'orderAligned=', $orderAligned ? 'yes' : 'no', "\n";
echo 'coverage=', $coverage ? 'yes' : 'no', "\n";
echo 'bestIsTop=', $bestIsTop ? 'yes' : 'no', "\n";
echo 'bestEntIsMax=', $bestEntIsMax ? 'yes' : 'no', "\n";
echo 'ref0EntWins=', $ref0EntWins ? 'yes' : 'no', "\n";
echo 'ref1ContWins=', $ref1ContWins ? 'yes' : 'no', "\n";
echo 'ref2ContWins=', $ref2ContWins ? 'yes' : 'no', "\n";
echo 'topLabel=', $res['label'], "\n";
echo 'known=', $known ? 'yes' : 'no', "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
echo 'algorithmOk=', $algorithmOk ? 'yes' : 'no', "\n";
echo 'policyOk=', $policyOk ? 'yes' : 'no', "\n";
echo 'provOk=', $provOk ? 'yes' : 'no', "\n";
echo 'truncOk=', $truncOk ? 'yes' : 'no', "\n";
echo 'perTruncOk=', $perTruncOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
labels=3
refs=3
best=0
order=0,1,2
orderAligned=yes
coverage=yes
bestIsTop=yes
bestEntIsMax=yes
ref0EntWins=yes
ref1ContWins=yes
ref2ContWins=yes
topLabel=partial
known=yes
finite=yes
repeatOk=yes
algorithmOk=yes
policyOk=yes
provOk=yes
truncOk=yes
perTruncOk=yes
