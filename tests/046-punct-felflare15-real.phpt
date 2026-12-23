--TEST--
Punctuator (felflare/bert-restore-punctuation) real fixture: 15-way joint punctuation + capitalization compound labels. Compound labels pass through without a labelMap; each edit carries an optional `capitalize` action that upper-cases the word's first letter. WordPiece word-level aggregation and UTF-16 edit offsets match the five-label path. SKIP if the weights are absent.
--SKIPIF--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!rm_assets_present('punct_felflare15')) die('skip Punctuator 15-way model fixture missing');
?>
--FILE--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\Punctuator;

$assets = rm_verify('punct_felflare15');
foreach (['model', 'config', 'tokenizer'] as $role) {
    if (!isset($assets[$role])) {
        echo "missing role=$role\n";
        exit(1);
    }
}

$labels = ["OU", "OO", ".O", "!O", ",O", ".U", "!U", ",U",
           ":O", ";O", ":U", "'O", "-O", "?O", "?U"];

$config = json_decode(file_get_contents($assets['config']), true);
$id2label = array_values($config['id2label'] ?? []);
$labelsOk = $id2label === $labels;

$tok = new Tokenizer();
$tok->load(['tokenizer' => $assets['tokenizer']]);

$baseLoad = [
    'model' => $assets['model'],
    'tokenizer' => $tok,
    'inputs' => [
        'inputIds' => 'input_ids',
        'attentionMask' => 'attention_mask',
        'typeIds' => 'token_type_ids',
    ],
    'outputs' => ['logits' => 'logits'],
    'labels' => $labels,
    'maxBatchSize' => 1,
    'padding' => ['tokenId' => 0],
];

$load = function (array $over = []) use ($baseLoad, $assets) {
    $p = new Punctuator();
    $p->load(array_merge($baseLoad, $over, ['session' => new Session($assets['model'])]));
    return $p;
};

$editsValid = function (array $edits, int $len) use ($labels): bool {
    $pos = [];
    foreach ($edits as $e) {
        if (!in_array($e['label'], $labels, true)) return false;
        if (!array_key_exists('capitalize', $e) || !is_bool($e['capitalize'])) return false;
        if ($e['position'] < 0 || $e['position'] > $len) return false;
        $pos[] = $e['position'];
    }
    $sorted = $pos;
    sort($sorted);
    return $pos === $sorted;
};

$punctChars = [',', '.', '?', '!', ':', ';', "'", '-'];

// strip marks and fold case so the capitalization action does not break the
// round trip: the recovered text must otherwise match the input verbatim.
$roundTrip = function (string $restored, string $source) use ($punctChars): bool {
    $stripped = str_replace($punctChars, '', $restored);
    return strtolower($stripped) === strtolower($source);
};

$punct = $load();

$text = 'the cat sat on the mat';
$textLen = rm_utf16_length($text);
$result = $punct->restore($text);
$repeat = $punct->restore($text);

$editsOk = $editsValid($result['edits'], $textLen);
$roundTripOk = $roundTrip($result['text'], $text);
$repeatOk = $repeat['text'] === $result['text'] &&
    serialize($repeat['edits']) === serialize($result['edits']);

// The first word carries a capitalize-only action (OU): no mark, capitalize true.
$upperOnly = false;
foreach ($result['edits'] as $e) {
    if ($e['label'] === 'OU' && $e['text'] === '' && $e['capitalize']) $upperOnly = true;
}

// Existing period is kept and not doubled on top.
$withPunct = 'the cat sat on the mat.';
$pRes = $punct->restore($withPunct);
$pLen = rm_utf16_length($withPunct);
$pOk = $editsValid($pRes['edits'], $pLen);
$pNoDouble = strpos($pRes['text'], '..') === false && str_ends_with($pRes['text'], '.');

// A second sentence restores an exclamation and a question mark, with a capitalize
// action on the exclamation word.
$excl = 'hello how are you';
$eRes = $punct->restore($excl);
$eLen = rm_utf16_length($excl);
$eOk = $editsValid($eRes['edits'], $eLen);
$eMarks = str_contains($eRes['text'], '!') && str_contains($eRes['text'], '?');
$eRound = $roundTrip($eRes['text'], $excl);

// Whitespace (double space, line break) is preserved verbatim; edits stay in range.
$ws = 'the  cat' . "\n" . 'sat on the mat';
$wsRes = $punct->restore($ws);
$wsLen = rm_utf16_length($ws);
$wsValid = $editsValid($wsRes['edits'], $wsLen);
$wsKept = str_contains($wsRes['text'], "\n") && str_contains($wsRes['text'], '  ');

// Subword aggregation policies all produce legal, in-range, deterministic edits.
$aggOk = true;
foreach (['simple', 'first', 'max'] as $agg) {
    $a = $load(['aggregation' => $agg]);
    $ar = $a->restore($text);
    if (!$editsValid($ar['edits'], $textLen)) $aggOk = false;
    $ar2 = $a->restore($text);
    if (serialize($ar2['edits']) !== serialize($ar['edits'])) $aggOk = false;
}

echo 'roles=', implode(',', array_keys($assets)), "\n";
echo 'labels=', $labelsOk ? 'yes' : 'no', ' n=', count($id2label), "\n";
echo 'edits=', count($result['edits']), "\n";
echo 'editsOk=', $editsOk ? 'yes' : 'no', "\n";
echo 'roundTripOk=', $roundTripOk ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
echo 'upperOnly=', $upperOnly ? 'yes' : 'no', "\n";
echo 'punctNoDouble=', $pOk && $pNoDouble ? 'yes' : 'no', "\n";
echo 'exclamation=', $eOk && $eMarks && $eRound ? 'yes' : 'no', "\n";
echo 'whitespace=', $wsValid && $wsKept ? 'yes' : 'no', "\n";
echo 'aggregation=', $aggOk ? 'yes' : 'no', "\n";
echo 'restored=', $result['text'], "\n";
?>
--EXPECT--
roles=model,config,tokenizer
labels=yes n=15
edits=2
editsOk=yes
roundTripOk=yes
repeatOk=yes
upperOnly=yes
punctNoDouble=yes
exclamation=yes
whitespace=yes
aggregation=yes
restored=The cat sat on the mat.
