--TEST--
Punctuator (DistilBERT EN) real fixture: 5-class label table, WordPiece word-level aggregation and an end-to-end restore. The raw 5 classes remap through labelMap to the frozen 5 labels (none/comma/period/question/exclamation); the exclamation class restores '!'. This checkpoint does not predict EXLAMATIONMARK on natural input, so this test does not cover that class's prediction ability; the raw-to-contract mapping and the labelId-to-'!' assembly are covered by the engine harness with synthetic logits. SKIP if the weights are absent.
--SKIPIF--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!rm_assets_present('punct_distilbert_en')) die('skip Punctuator model fixture missing');
?>
--FILE--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\Punctuator;

$assets = rm_verify('punct_distilbert_en');
foreach (['model', 'config', 'tokenizer'] as $role) {
    if (!isset($assets[$role])) {
        echo "missing role=$role\n";
        exit(1);
    }
}

$config = json_decode(file_get_contents($assets['config']), true);
$id2label = $config['id2label'] ?? [];
$expected = ['QUESTIONMARK', 'EXLAMATIONMARK', 'COMMA', 'O', 'PERIOD'];
$labelsOk = array_values($id2label) === $expected;

// Raw class id -> frozen 5-label contract id:
// 0 QUESTIONMARK -> question(3), 1 EXLAMATIONMARK -> exclamation(4), 2 COMMA -> comma(1),
// 3 O -> none(0), 4 PERIOD -> period(2).
$tok = new Tokenizer();
$tok->load(['tokenizer' => $assets['tokenizer']]);

$legal = ['none', 'comma', 'period', 'question', 'exclamation'];

$baseLoad = [
    'model' => $assets['model'],
    'tokenizer' => $tok,
    'inputs' => ['inputIds' => 'input_ids', 'attentionMask' => 'attention_mask'],
    'outputs' => ['logits' => 'logits'],
    'labels' => $legal,
    'labelMap' => [3, 4, 1, 0, 2],
    'maxBatchSize' => 1,
    'padding' => ['tokenId' => 0],
];

$load = function (array $over = []) use ($baseLoad, $assets) {
    $p = new Punctuator();
    $p->load(array_merge($baseLoad, $over, ['session' => new Session($assets['model'])]));
    return $p;
};

$editsValid = function (array $edits, int $len) use ($legal): bool {
    $pos = [];
    foreach ($edits as $e) {
        if (!in_array($e['label'], $legal, true)) return false;
        if ($e['position'] < 0 || $e['position'] > $len) return false;
        $pos[] = $e['position'];
    }
    $sorted = $pos;
    sort($sorted);
    return $pos === $sorted;
};

$punct = $load();

$text = 'The cat sat on the mat';
$textLen = rm_utf16_length($text);
$result = $punct->restore($text);
$repeat = $punct->restore($text);

$editsOk = $editsValid($result['edits'], $textLen);
$stripped = str_replace([',', '.', '?', '!'], '', $result['text']);
$roundTripOk = $stripped === $text;

$repeatOk = $repeat['text'] === $result['text'] &&
    serialize($repeat['edits']) === serialize($result['edits']);

// Existing period: the mark is kept and a new one is not doubled on top.
$withPunct = 'The cat sat on the mat.';
$pRes = $punct->restore($withPunct);
$pLen = rm_utf16_length($withPunct);
$pOk = $editsValid($pRes['edits'], $pLen);
$pNoDouble = strpos($pRes['text'], '..') === false &&
             strpos($pRes['text'], ',,') === false &&
             strpos($pRes['text'], '??') === false;
$pKept = str_ends_with($pRes['text'], '.');

// Existing comma and question mark are kept verbatim and not doubled.
$cq = 'The cat, sat on the mat?';
$cqRes = $punct->restore($cq);
$cqLen = rm_utf16_length($cq);
$cqValid = $editsValid($cqRes['edits'], $cqLen);
$cqNoDouble = strpos($cqRes['text'], ',,') === false && strpos($cqRes['text'], '??') === false;
$cqKept = str_contains($cqRes['text'], ',') && str_ends_with($cqRes['text'], '?');

// Whitespace (double space, line break) is preserved verbatim; edits stay in range.
$ws = 'The  cat' . "\n" . 'sat on the mat';
$wsRes = $punct->restore($ws);
$wsLen = rm_utf16_length($ws);
$wsValid = $editsValid($wsRes['edits'], $wsLen);
$wsKept = str_contains($wsRes['text'], "\n") && str_contains($wsRes['text'], '  ');

// Subword aggregation policies simple/first/max all produce legal, in-range,
// deterministic edits; the policy is a load-time contract option.
$aggOk = true;
foreach (['simple', 'first', 'max'] as $agg) {
    $a = $load(['aggregation' => $agg]);
    $ar = $a->restore($text);
    if (!$editsValid($ar['edits'], $textLen)) $aggOk = false;
    $ar2 = $a->restore($text);
    if (serialize($ar2['edits']) !== serialize($ar['edits'])) $aggOk = false;
}

// A sequence over the declared maxSequenceLength is rejected rather than
// decoded on a truncated window.
$long = 'The cat sat on the mat and looked around quietly before walking home';
$longRejected = false;
try {
    $tiny = $load(['maxSequenceLength' => 4]);
    $tiny->restore($long);
} catch (\OnnxRuntime\Text\TextException $t) {
    $longRejected = explode(':', $t->getMessage())[0] === 'INPUT_TOO_LONG';
}

// Supplementary-plane ideograph: offsets are UTF-16 code units (surrogate pair
// counts as two), so no edit may exceed the UTF-16 length.
$supp = 'The cat sat on the mat 𠀀';
$sRes = $punct->restore($supp);
$sLen = rm_utf16_length($supp);
$sOk = $editsValid($sRes['edits'], $sLen);
$sRound = str_replace([',', '.', '?', '!'], '', $sRes['text']) === $supp;

echo 'roles=', implode(',', array_keys($assets)), "\n";
echo 'labels=', $labelsOk ? 'yes' : 'no', ' n=', count($id2label), "\n";
echo 'edits=', count($result['edits']), "\n";
echo 'editsOk=', $editsOk ? 'yes' : 'no', "\n";
echo 'roundTripOk=', $roundTripOk ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
echo 'punctNoDouble=', $pNoDouble && $pOk && $pKept ? 'yes' : 'no', "\n";
echo 'commaQuestion=', $cqValid && $cqNoDouble && $cqKept ? 'yes' : 'no', "\n";
echo 'whitespace=', $wsValid && $wsKept ? 'yes' : 'no', "\n";
echo 'aggregation=', $aggOk ? 'yes' : 'no', "\n";
echo 'tooLong=', $longRejected ? 'yes' : 'no', "\n";
echo 'suppOffset=', $sOk && $sRound ? 'yes' : 'no', "\n";
echo 'restored=', $result['text'], "\n";
?>
--EXPECT--
roles=model,config,tokenizer
labels=yes n=5
edits=1
editsOk=yes
roundTripOk=yes
repeatOk=yes
punctNoDouble=yes
commaQuestion=yes
whitespace=yes
aggregation=yes
tooLong=yes
suppOffset=yes
restored=The cat sat on the mat.
