--TEST--
NER: real bert-base-NER quantized weights decode word-level entities through the tokenizer + core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!rm_assets_present('bert_ner')) die('skip NER model fixture missing');
?>
--FILE--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\Ner;

$assets = rm_verify('bert_ner');
$cfg = json_decode(file_get_contents($assets['config']), true);
$labels = array_values($cfg['id2label']);
// The decoder strips the B-/I- BIO prefix, so the entity label is the type.
$typeSet = [];
foreach ($labels as $label) {
    $dash = strpos($label, '-');
    $type = $dash === false ? $label : substr($label, $dash + 1);
    $typeSet[$type] = true;
}

$tok = new Tokenizer();
$tok->load(['tokenizer' => $assets['tokenizer']]);

$ner = new Ner();
$ner->load([
    'model' => $assets['model'],
    'session' => new Session($assets['model']),
    'tokenizer' => $tok,
    'inputs' => [
        'inputIds' => 'input_ids',
        'attentionMask' => 'attention_mask',
        'typeIds' => 'token_type_ids',
    ],
    'outputs' => ['logits' => 'logits'],
    'id2label' => $labels,
    'labelScheme' => 'bio',
    'aggregation' => 'simple',
    'padding' => ['tokenId' => 0],
]);

$text = 'John Smith works at Apple in London.';
$textLen = rm_utf16_length($text);
$run = function () use ($ner, $text) { return $ner->extractEntities([$text]); };
$entities = $run()[0];
$repeat = $run()[0];

$known = true;
$finite = true;
$inRange = true;
$types = [];
foreach ($entities as $e) {
    if (!isset($typeSet[$e['label']])) $known = false;
    if (!rm_probability($e['score'])) $finite = false;
    if ($e['start'] < 0 || $e['end'] > $textLen || $e['start'] >= $e['end']) $inRange = false;
    $types[$e['label']] = true;
}

$repeatOk = count($repeat) === count($entities);
if ($repeatOk) {
    foreach ($entities as $i => $e) {
        if ($repeat[$i]['label'] !== $e['label'] || $repeat[$i]['text'] !== $e['text'] ||
            $repeat[$i]['start'] !== $e['start'] || $repeat[$i]['end'] !== $e['end']) {
            $repeatOk = false;
        }
    }
}
ksort($types);

echo 'labels=', count($labels), "\n";
echo 'entities=', count($entities), "\n";
foreach ($entities as $e) {
    echo 'entity=', $e['label'], ':', $e['text'], ' [', $e['start'], ',', $e['end'], "]\n";
}
echo 'types=', implode(',', array_keys($types)), "\n";
echo 'known=', $known ? 'yes' : 'no', "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'inRange=', $inRange ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
labels=9
entities=3
entity=PER:John Smith [0,10]
entity=ORG:Apple [20,25]
entity=LOC:London [29,35]
types=LOC,ORG,PER
known=yes
finite=yes
inRange=yes
repeatOk=yes
