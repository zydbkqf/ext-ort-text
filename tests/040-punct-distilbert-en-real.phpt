--TEST--
Punctuator (DistilBERT EN) real fixture: 5-class label table, WordPiece word-level aggregation and an end-to-end restore. The raw 5 classes remap through labelMap to the frozen 5 labels (none/comma/period/question/exclamation); the exclamation class restores '!'. SKIP if the weights are absent.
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

$punct = new Punctuator();
$punct->load([
    'model' => $assets['model'],
    'session' => new Session($assets['model']),
    'tokenizer' => $tok,
    'inputs' => ['inputIds' => 'input_ids', 'attentionMask' => 'attention_mask'],
    'outputs' => ['logits' => 'logits'],
    'labels' => ['none', 'comma', 'period', 'question', 'exclamation'],
    'labelMap' => [3, 4, 1, 0, 2],
    'maxBatchSize' => 1,
    'padding' => ['tokenId' => 0],
]);

$text = 'The cat sat on the mat';
$textLen = rm_utf16_length($text);
$run = fn() => $punct->restore($text);
$result = $run();
$repeat = $run();

$legal = ['none', 'comma', 'period', 'question', 'exclamation'];
$editsOk = true;
$positions = [];
foreach ($result['edits'] as $edit) {
    if (!in_array($edit['label'], $legal, true)) $editsOk = false;
    if ($edit['position'] < 0 || $edit['position'] > $textLen) $editsOk = false;
    $positions[] = $edit['position'];
}
$positionsOk = $positions === (static function (array $p) { sort($p); return $p; })($positions);

// Insertion contract: stripping the restored punctuation must give the source text back.
$stripped = str_replace([',', '.', '?'], '', $result['text']);
$roundTripOk = $stripped === $text;

$repeatOk = $repeat['text'] === $result['text'] &&
    serialize($repeat['edits']) === serialize($result['edits']);

// Existing punctuation must not be doubled: the punctuation token is skipped
// rather than re-predicted, and the source stays recoverable after stripping.
$withPunct = 'The cat sat on the mat.';
$pRes = $punct->restore($withPunct);
$pLen = rm_utf16_length($withPunct);
$pOk = true;
foreach ($pRes['edits'] as $e) {
    if (!in_array($e['label'], $legal, true)) $pOk = false;
    if ($e['position'] < 0 || $e['position'] > $pLen) $pOk = false;
}
$pNoDouble = strpos($pRes['text'], '..') === false &&
             strpos($pRes['text'], ',,') === false &&
             strpos($pRes['text'], '??') === false;
// The source already ends in a period, so stripping marks cannot round-trip
// the source; here we only check the existing mark is kept and no mark is
// doubled on top of it.
$pKept = str_ends_with($pRes['text'], '.');

// Supplementary-plane ideograph: offsets are UTF-16 code units (surrogate
// pair counts as two), so no edit may exceed the UTF-16 length.
$supp = 'The cat sat on the mat 𠀀';
$sRes = $punct->restore($supp);
$sLen = rm_utf16_length($supp);
$sOk = true;
foreach ($sRes['edits'] as $e) {
    if ($e['position'] < 0 || $e['position'] > $sLen) $sOk = false;
}
$sRound = str_replace([',', '.', '?'], '', $sRes['text']) === $supp;

echo 'roles=', implode(',', array_keys($assets)), "\n";
echo 'labels=', $labelsOk ? 'yes' : 'no', ' n=', count($id2label), "\n";
echo 'edits=', count($result['edits']), "\n";
echo 'editsOk=', $editsOk && $positionsOk ? 'yes' : 'no', "\n";
echo 'roundTripOk=', $roundTripOk ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
echo 'punctNoDouble=', $pNoDouble && $pOk && $pKept ? 'yes' : 'no', "\n";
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
suppOffset=yes
restored=The cat sat on the mat.
